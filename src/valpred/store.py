"""SQLite storage for parsed matches.

One file, no server, and queryable from pandas/R/duckdb for modelling. Writes
are idempotent: re-ingesting a match replaces its rows, so a backfill can be
run repeatedly without creating duplicates.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from .models import Match

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    match_id      INTEGER PRIMARY KEY,
    url           TEXT,
    scheduled_at  TEXT,
    status        TEXT,
    best_of       INTEGER,
    patch         TEXT,
    event_id      INTEGER,
    event_name    TEXT,
    event_series  TEXT,
    team1_id      INTEGER,
    team1_name    TEXT,
    team2_id      INTEGER,
    team2_name    TEXT,
    team1_score   INTEGER,
    team2_score   INTEGER,
    winner        INTEGER,
    veto_note     TEXT,
    ingested_at   TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_matches_scheduled ON matches (scheduled_at);
CREATE INDEX IF NOT EXISTS idx_matches_event ON matches (event_id);
CREATE INDEX IF NOT EXISTS idx_matches_team1 ON matches (team1_id);
CREATE INDEX IF NOT EXISTS idx_matches_team2 ON matches (team2_id);

CREATE TABLE IF NOT EXISTS maps (
    match_id        INTEGER NOT NULL,
    map_order       INTEGER NOT NULL,
    game_id         INTEGER,
    map_name        TEXT,
    team1_score     INTEGER,
    team2_score     INTEGER,
    winner          INTEGER,
    picked_by       INTEGER,
    duration_seconds INTEGER,
    team1_ct_rounds INTEGER,
    team1_t_rounds  INTEGER,
    team2_ct_rounds INTEGER,
    team2_t_rounds  INTEGER,
    team1_ot_rounds INTEGER,
    team2_ot_rounds INTEGER,
    overtime        INTEGER,
    PRIMARY KEY (match_id, map_order),
    FOREIGN KEY (match_id) REFERENCES matches (match_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_maps_name ON maps (map_name);

CREATE TABLE IF NOT EXISTS odds (
    match_id      INTEGER NOT NULL,
    book          TEXT NOT NULL,
    team          INTEGER NOT NULL,
    decimal_odds  REAL,
    PRIMARY KEY (match_id, book, team),
    FOREIGN KEY (match_id) REFERENCES matches (match_id) ON DELETE CASCADE
);

-- One row per player per scoreboard. ``map_order`` 0 is the series total,
-- which is the match lineup; 1..n are the individual maps. The lineup rows are
-- what the roster models read: five players per team per match, so a stand-in
-- or a rebuilt roster is visible in the data instead of hidden inside a team
-- rating built from past results.
CREATE TABLE IF NOT EXISTS player_stats (
    match_id      INTEGER NOT NULL,
    map_order     INTEGER NOT NULL,
    team          INTEGER NOT NULL,
    player_id     INTEGER NOT NULL,
    player_name   TEXT,
    team_tag      TEXT,
    agents        TEXT,
    rating2       REAL,
    acs           REAL,
    kills         INTEGER,
    deaths        INTEGER,
    assists       INTEGER,
    kd_diff       INTEGER,
    kast_pct      REAL,
    adr           REAL,
    hs_pct        REAL,
    first_kills   INTEGER,
    first_deaths  INTEGER,
    fk_diff       INTEGER,
    PRIMARY KEY (match_id, map_order, team, player_id),
    FOREIGN KEY (match_id) REFERENCES matches (match_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_player_stats_player ON player_stats (player_id);
CREATE INDEX IF NOT EXISTS idx_player_stats_lineup ON player_stats (map_order, match_id);

CREATE TABLE IF NOT EXISTS players (
    player_id INTEGER PRIMARY KEY,
    name      TEXT
);

CREATE TABLE IF NOT EXISTS teams (
    team_id   INTEGER PRIMARY KEY,
    name      TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id  INTEGER PRIMARY KEY,
    name      TEXT
);

-- Bookkeeping for the historical backfill: one row per event the backfill has
-- looked at, so a re-run can skip finished events instead of re-reading them.
CREATE TABLE IF NOT EXISTS event_backfill (
    event_id          INTEGER PRIMARY KEY,
    name              TEXT,
    url               TEXT,
    season            INTEGER,  -- season in the event name, e.g. 2026
    vlr_status        TEXT,   -- completed / ongoing / upcoming, as vlr listed it
    state             TEXT,   -- done / partial / out_of_window / failed
    first_match_date  TEXT,
    last_match_date   TEXT,
    matches_listed    INTEGER,
    matches_in_window INTEGER,
    matches_stored    INTEGER,
    matches_failed    INTEGER,
    updated_at        TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

MATCH_COLUMNS = [
    "match_id",
    "url",
    "scheduled_at",
    "status",
    "best_of",
    "patch",
    "event_id",
    "event_name",
    "event_series",
    "team1_id",
    "team1_name",
    "team2_id",
    "team2_name",
    "team1_score",
    "team2_score",
    "winner",
    "veto_note",
]

PLAYER_COLUMNS = [
    "match_id",
    "map_order",
    "team",
    "player_id",
    "player_name",
    "team_tag",
    "agents",
    "rating2",
    "acs",
    "kills",
    "deaths",
    "assists",
    "kd_diff",
    "kast_pct",
    "adr",
    "hs_pct",
    "first_kills",
    "first_deaths",
    "fk_diff",
]

MAP_COLUMNS = [
    "match_id",
    "map_order",
    "game_id",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
    "picked_by",
    "duration_seconds",
    "team1_ct_rounds",
    "team1_t_rounds",
    "team2_ct_rounds",
    "team2_t_rounds",
    "team1_ot_rounds",
    "team2_ot_rounds",
    "overtime",
]

# Every table, in a fixed order: what ``counts``, ``export_csv`` and the merge
# iterate over. ``matches`` comes first because the others reference it.
TABLES = (
    "matches",
    "maps",
    "odds",
    "player_stats",
    "players",
    "teams",
    "events",
    "event_backfill",
)

DEFAULT_DB_PATH = Path("data/valorant.sqlite")


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        if self.path.parent and str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- writes --------------------------------------------------------------

    def upsert_match(self, match: Match) -> None:
        row = match.as_dict()
        placeholders = ", ".join("?" for _ in MATCH_COLUMNS)
        columns = ", ".join(MATCH_COLUMNS)
        self.conn.execute(
            f"INSERT OR REPLACE INTO matches ({columns}, ingested_at) "
            f"VALUES ({placeholders}, CURRENT_TIMESTAMP)",
            [row.get(c) for c in MATCH_COLUMNS],
        )

        self.conn.execute("DELETE FROM maps WHERE match_id = ?", (match.match_id,))
        if match.maps:
            columns = ", ".join(MAP_COLUMNS)
            placeholders = ", ".join("?" for _ in MAP_COLUMNS)
            self.conn.executemany(
                f"INSERT INTO maps ({columns}) VALUES ({placeholders})",
                [[m.as_dict().get(c) for c in MAP_COLUMNS] for m in match.maps],
            )

        self.conn.execute(
            "DELETE FROM player_stats WHERE match_id = ?", (match.match_id,)
        )
        players = [p for p in match.players if p.player_id is not None]
        if players:
            columns = ", ".join(PLAYER_COLUMNS)
            placeholders = ", ".join("?" for _ in PLAYER_COLUMNS)
            self.conn.executemany(
                f"INSERT OR REPLACE INTO player_stats ({columns}) VALUES ({placeholders})",
                [[p.as_dict().get(c) for c in PLAYER_COLUMNS] for p in players],
            )
            self.conn.executemany(
                "INSERT OR REPLACE INTO players (player_id, name) VALUES (?, ?)",
                sorted({(p.player_id, p.player_name) for p in players}),
            )

        self.conn.execute("DELETE FROM odds WHERE match_id = ?", (match.match_id,))
        if match.odds:
            self.conn.executemany(
                "INSERT OR REPLACE INTO odds (match_id, book, team, decimal_odds) "
                "VALUES (?, ?, ?, ?)",
                [(o.match_id, o.book, o.team, o.decimal_odds) for o in match.odds],
            )

        for team_id, name in (
            (match.team1_id, match.team1_name),
            (match.team2_id, match.team2_name),
        ):
            if team_id is not None:
                self.conn.execute(
                    "INSERT OR REPLACE INTO teams (team_id, name) VALUES (?, ?)",
                    (team_id, name),
                )
        if match.event_id is not None:
            self.conn.execute(
                "INSERT OR REPLACE INTO events (event_id, name) VALUES (?, ?)",
                (match.event_id, match.event_name),
            )
        self.conn.commit()

    def upsert_matches(self, matches: Iterable[Match]) -> int:
        count = 0
        for match in matches:
            self.upsert_match(match)
            count += 1
        return count

    # -- reads ---------------------------------------------------------------

    def has_match(self, match_id: int) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM matches WHERE match_id = ? AND status = 'final'", (match_id,)
        )
        return cur.fetchone() is not None

    def record_event_backfill(self, **fields) -> None:
        """Write (or overwrite) one event's backfill bookkeeping row."""
        columns = [
            "event_id",
            "name",
            "url",
            "season",
            "vlr_status",
            "state",
            "first_match_date",
            "last_match_date",
            "matches_listed",
            "matches_in_window",
            "matches_stored",
            "matches_failed",
        ]
        self.conn.execute(
            f"INSERT OR REPLACE INTO event_backfill ({', '.join(columns)}, updated_at) "
            f"VALUES ({', '.join('?' for _ in columns)}, CURRENT_TIMESTAMP)",
            [fields.get(c) for c in columns],
        )
        self.conn.commit()

    def event_backfill_state(self, event_id: int) -> Optional[str]:
        """The state recorded for an event, or None if it was never visited."""
        row = self.conn.execute(
            "SELECT state FROM event_backfill WHERE event_id = ?", (event_id,)
        ).fetchone()
        return row["state"] if row else None

    def event_backfill_rows(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM event_backfill ORDER BY last_match_date DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        out = {}
        for table in TABLES:
            out[table] = self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return out

    def summary(self) -> dict[str, Optional[str]]:
        row = self.conn.execute(
            "SELECT MIN(scheduled_at) AS first, MAX(scheduled_at) AS last FROM matches"
        ).fetchone()
        return {"first_match": row["first"], "last_match": row["last"]}

    def season_counts(self) -> dict[str, int]:
        """Matches per calendar year, the shape a training window is cut on."""
        rows = self.conn.execute(
            "SELECT substr(scheduled_at, 1, 4) AS season, COUNT(*) AS n FROM matches "
            "WHERE scheduled_at IS NOT NULL GROUP BY season ORDER BY season"
        ).fetchall()
        return {r["season"]: r["n"] for r in rows}

    def merge_from(self, other: Path | str) -> dict[str, int]:
        """Copy every row of another valpred database into this one.

        Why this exists: a backfill is one long chain of polite, rate-limited
        requests, so the quickest way to re-scrape several seasons is to run one
        process per season window into its own file and merge them afterwards.
        SQLite takes one writer at a time, which is why they cannot share a file
        while running.

        The merge is idempotent for the same reason the ingest is: every table
        has a primary key and rows are replaced, not appended, so merging the
        same file twice changes nothing. ``maps`` and ``odds`` are deleted
        per match first, so a match whose map list shrank upstream does not keep
        its stale rows.
        """
        other = Path(other)
        if not other.is_file():
            raise FileNotFoundError(other)
        before = self.counts()
        self.conn.execute("ATTACH DATABASE ? AS src", (str(other),))
        try:
            self.conn.execute(
                "DELETE FROM maps WHERE match_id IN (SELECT match_id FROM src.maps)"
            )
            self.conn.execute(
                "DELETE FROM odds WHERE match_id IN (SELECT match_id FROM src.odds)"
            )
            self.conn.execute(
                "DELETE FROM player_stats WHERE match_id IN "
                "(SELECT match_id FROM src.player_stats)"
            )
            for table in TABLES:
                self.conn.execute(
                    f"INSERT OR REPLACE INTO {table} SELECT * FROM src.{table}"
                )
            self.conn.commit()
        finally:
            self.conn.execute("DETACH DATABASE src")
        after = self.counts()
        return {table: after[table] - before[table] for table in after}

    def export_csv(self, out_dir: Path | str) -> list[Path]:
        """Dump each table to CSV for modelling outside SQLite."""
        import csv

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for table in TABLES:
            cur = self.conn.execute(f"SELECT * FROM {table}")
            rows = cur.fetchall()
            path = out_dir / f"{table}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([d[0] for d in cur.description])
                writer.writerows([list(r) for r in rows])
            written.append(path)
        return written
