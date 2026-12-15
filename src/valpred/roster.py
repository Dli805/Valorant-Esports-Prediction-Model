"""Reading rosters out of the database, and describing how much they move.

This module holds the *descriptive* side of the roster data — the questions you
have to answer before fitting anything, because they decide whether there is
anything to fit:

- **Coverage.** Does vlr publish a scoreboard for the matches in the training
  window? A feature present on 60% of matches is a different proposition from
  one present on 99%.
- **Churn.** How often does a tier-1 team change a player between consecutive
  matches? If the answer is "almost never", then lineups carry no information a
  team rating does not already have, and the whole idea fails for a reason that
  has nothing to do with the model.
- **Transfers.** Which players moved between teams, and how much play each
  roster has together? A transfer is the case where a player rating should beat
  a team rating outright, because the receiving team is stronger before it has
  played a match.

The rating itself lives in :mod:`valpred.playerrate`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from .dataset import Contest


def player_names(db: Path | str) -> dict[int, str]:
    """Latest name on record per player id, for printing readable tables."""
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT player_id, name FROM players").fetchall()
    except sqlite3.OperationalError:  # a database written before rosters existed
        return {}
    finally:
        conn.close()
    return {r["player_id"]: r["name"] for r in rows if r["name"]}


def lineup_coverage(contests: Iterable[Contest]) -> dict:
    """How much of the training set has a lineup on record, by season."""
    per_season: dict[int, list[int]] = {}
    sizes: dict[int, int] = {}
    for c in contests:
        bucket = per_season.setdefault(c.season, [0, 0])
        bucket[0] += 1
        if c.lineup1 and c.lineup2:
            bucket[1] += 1
        for lineup in (c.lineup1, c.lineup2):
            if lineup:
                sizes[len(lineup)] = sizes.get(len(lineup), 0) + 1
    total = sum(b[0] for b in per_season.values())
    covered = sum(b[1] for b in per_season.values())
    return {
        "matches": total,
        "with_lineups": covered,
        "share": round(covered / total, 3) if total else None,
        "per_season": {
            str(s): {"matches": b[0], "with_lineups": b[1],
                     "share": round(b[1] / b[0], 3) if b[0] else None}
            for s, b in sorted(per_season.items())
        },
        # Five is the expected lineup size; anything else is a sub appearing on
        # the combined scoreboard, or a half-published page.
        "lineup_sizes": {str(k): v for k, v in sorted(sizes.items())},
    }


def transfers(contests: Iterable[Contest], top: Optional[int] = None) -> dict:
    """Players seen on more than one team, and how much they played for each.

    Only moves *inside the training window* are visible, and a player who
    appears once for a team is usually a stand-in rather than a signing, so the
    count per team is reported next to the move.
    """
    appearances: dict[int, dict[int, int]] = {}
    team_names: dict[int, str] = {}
    for c in contests:
        if c.team1_name:
            team_names[c.team1] = c.team1_name
        if c.team2_name:
            team_names[c.team2] = c.team2_name
        for team, lineup in ((c.team1, c.lineup1), (c.team2, c.lineup2)):
            for player in lineup:
                appearances.setdefault(player, {})[team] = (
                    appearances.setdefault(player, {}).get(team, 0) + 1
                )
    movers = {p: teams for p, teams in appearances.items() if len(teams) > 1}
    rows = [
        {
            "player_id": player,
            "teams": len(teams),
            "matches": sum(teams.values()),
            "per_team": [
                {"team": team_names.get(t, str(t)), "matches": n}
                for t, n in sorted(teams.items(), key=lambda kv: kv[1], reverse=True)
            ],
        }
        for player, teams in movers.items()
    ]
    rows.sort(key=lambda r: (-r["teams"], -r["matches"]))
    return {
        "players_seen": len(appearances),
        "players_on_more_than_one_team": len(movers),
        "share": round(len(movers) / len(appearances), 3) if appearances else None,
        "most_travelled": rows[:top] if top else rows,
    }


__all__ = ["lineup_coverage", "player_names", "transfers"]
