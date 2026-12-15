"""The answer sheet: an event's published bracket, simulated, written out.

This is where the project's layers meet. The pipeline has the results, a rating
model turns them into a per-match probability, :mod:`valpred.bracketpage` reads
the bracket vlr has published for an event nobody has played yet, and
:mod:`valpred.simulate` plays that bracket tens of thousands of times. What is
left is to say it in the form a Pick'ems asks:

- **Per team** — champion, grand final, top four, mean finishing place.
- **Per fixture** — for the opening round, where both sides are known, the plain
  match probability. For a later fixture, who is likely to be *in* it at all,
  and how often each occupant wins it.

Two things in that list are worth being careful about, because they are easy to
report in a way that quietly misleads.

**A later fixture's probabilities are joint, not conditional.** "Paper Rex wins
the upper final" means "Paper Rex gets to the upper final *and* wins it", and
that number is small for reasons that have nothing to do with the final itself.
So both are printed: ``p_in`` (reaches it) and ``p_win_given_in`` (wins it, once
there). The second is the one that is about the match; the first is about the
bracket.

**A team nobody has seen is not a 50-50 team, and not a strong one either.** A
slot still being decided by a qualifier enters as an unrated entrant: the
model's opening rating, with its opening uncertainty. Under Glicko that means a
rating deviation of 350, which flattens every probability it appears in toward
50% — the model saying it does not know, which is true, rather than guessing.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

from .bracketpage import published_tournament
from .dataset import Contest
from .simulate import simulate_event

UNRATED = "TBD (to be decided)"


def event_rows(db: str | Path, event_id: int) -> list[dict]:
    """The scheduled matches of one event, played or not.

    :func:`valpred.dataset.load_contests` deliberately returns only finished
    matches, because a rating model must never be fitted on a result that does
    not exist. A forecast needs the opposite: the fixtures that have *not* been
    played. So this reads them straight from the table.
    """
    import sqlite3

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT match_id, event_id, event_name, event_series, best_of, status, "
            "scheduled_at, team1_name, team2_name FROM matches WHERE event_id = ? "
            "ORDER BY scheduled_at, match_id",
            (event_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def find_event(db: str | Path, token: str) -> tuple[int, str]:
    """An event by vlr id or by a piece of its name, newest first on a tie."""
    import sqlite3

    conn = sqlite3.connect(str(db))
    try:
        if str(token).isdigit():
            row = conn.execute(
                "SELECT event_id, event_name FROM matches WHERE event_id = ? LIMIT 1",
                (int(token),),
            ).fetchone()
            if row:
                return int(row[0]), row[1] or str(token)
            raise SystemExit(f"no event {token} in {db}")
        hits = conn.execute(
            "SELECT event_id, event_name, MAX(scheduled_at) AS last FROM matches "
            "WHERE event_name LIKE ? GROUP BY 1, 2 ORDER BY last DESC",
            (f"%{token}%",),
        ).fetchall()
    finally:
        conn.close()
    if not hits:
        raise SystemExit(f"no event in {db} whose name contains {token!r}")
    return int(hits[0][0]), hits[0][1] or str(token)


def build_forecast(
    db: str | Path,
    event_id: int,
    event_name: str,
    html: str,
    history: Sequence[Contest],
    model: Any,
    runs: int = 20000,
    seed: int = 0,
    match_uncertainty: bool = False,
    sd_scale: float = 0.0,
) -> dict:
    """Fit, simulate and collect everything the report needs.

    ``history`` must be the matches played *before* this event's first fixture,
    and nothing else. That is the same freeze the event backtest uses, and the
    reason a forecast made now can be compared with the ones scored there.
    """
    rows = event_rows(db, event_id)
    if not rows:
        raise SystemExit(f"no fixtures for event {event_id} in {db}; run `valpred event {event_id}`")
    first = min(r["scheduled_at"] for r in rows if r["scheduled_at"])
    best_of = {r["match_id"]: r["best_of"] or 3 for r in rows}
    labels = {r["match_id"]: r["event_series"] for r in rows}
    schedule = {r["match_id"]: r["scheduled_at"] for r in rows}

    tournament = published_tournament(
        html,
        event_id=event_id,
        name=event_name,
        best_of=best_of,
        labels=labels,
    )
    # A slot the draw has not filled is given a negative id by the bracket
    # reader; name it so the report does not print a bare "-1".
    for team in tournament.entrants:
        if team < 0:
            tournament.names[team] = UNRATED

    fitted = model.fit(list(history))
    forecast = simulate_event(
        tournament,
        fitted,
        runs=runs,
        seed=seed,
        sample=sd_scale > 0,
        sd_scale=sd_scale,
        match_uncertainty=match_uncertainty,
        as_of=first,
    )

    from .bracketpage import match_ids

    ids = match_ids(html)
    fixtures = []
    for fx in tournament.fixtures():
        row = dict(forecast.fixtures.get(fx.key, {}))
        mid = ids.get(fx.key)
        row.update(
            {
                "key": fx.key,
                "label": fx.label,
                "best_of": fx.best_of,
                "match_id": mid,
                "scheduled_at": schedule.get(mid),
                "known_sides": sum(
                    1 for s in (fx.side1, fx.side2) if getattr(s, "team", None) is not None
                ),
                "url": f"https://www.vlr.gg/{mid}" if mid else None,
            }
        )
        fixtures.append(row)

    return {
        "event": {"id": event_id, "name": event_name, "first_match": first},
        "model": getattr(fitted, "name", type(fitted).__name__),
        "config": asdict(fitted.config) if hasattr(fitted, "config") else {},
        "runs": runs,
        "fitted_on": len(history),
        "variant": "match-uncertainty" if match_uncertainty else ("sampled" if sd_scale else "point"),
        "format": tournament.describe(),
        "notes": list(tournament.notes),
        "teams": [
            {
                **t.as_dict(),
                "rd": round(getattr(fitted, "rd", lambda *_: float("nan"))(t.team, first), 1)
                if hasattr(fitted, "rd")
                else None,
                "matches": fitted.games(t.team) if hasattr(fitted, "games") else None,
            }
            for t in forecast.ranked()
        ],
        "fixtures": fixtures,
    }


# -- rendering ---------------------------------------------------------------


def _pct(x: Optional[float]) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.1f}%"


def _decider(out: dict) -> tuple[Optional[dict], dict[int, float]]:
    """The fixture that settles the event, and how often each team reaches it.

    Named from the label rather than guessed from the tree, because vlr's own
    label is the thing a Pick'ems is phrased in ("who wins the grand final?").
    Some formats have no such match at all — three teams qualify and the trees
    simply end — and then there is nothing to report and the finishing place has
    to do.
    """
    for fixture in out["fixtures"]:
        label = (fixture.get("label") or "").lower()
        if "grand final" in label:
            return fixture, {s["team_id"]: s["p_in"] for s in fixture.get("sides", [])}
    return None, {}


def render_markdown(out: dict) -> str:
    """The report a person fills a Pick'ems from."""
    ev = out["event"]
    lines: list[str] = []
    lines.append(f"# Pick'ems forecast — {ev['name']}")
    lines.append("")
    lines.append(
        f"Forecast made before the event's first match ({ev['first_match'][:10]}), from "
        f"{out['fitted_on']:,} matches played strictly before it. Model: `{out['model']}`, "
        f"variant `{out['variant']}`, {out['runs']:,} simulated tournaments. "
        f"Bracket read from vlr's published tree for event {ev['id']}."
    )
    lines.append("")
    lines.append("## Who wins the event")
    lines.append("")
    lines.append(
        "`champion` is how often the team came first across the simulated runs; "
        "`top 4` how often it finished in the top four; `mean place` the average "
        "finish, which separates teams the title column cannot."
    )
    lines.append("")
    decider, reaches = _decider(out)
    column = f"Reaches {decider['label'].split(': ')[-1].lower()}" if decider else "Top 2"
    lines.append(f"| # | Team | Champion | {column} | Top 4 | Mean place | Rating | RD |")
    lines.append("| --: | --- | --: | --: | --: | --: | --: | --: |")
    for i, t in enumerate(out["teams"], 1):
        reach = reaches.get(t["team_id"], t["p_final"]) if decider else t["p_final"]
        lines.append(
            f"| {i} | {t['team']} | {_pct(t['p_champion'])} | {_pct(reach)} | "
            f"{_pct(t['p_top4'])} | {t['mean_place']:.2f} | {t['rating']:.0f} | "
            f"{t['rd'] if t['rd'] is not None else '-'} |"
        )
    if decider:
        lines.append("")
        lines.append(
            f"The second column is read off the **{decider['label']}** fixture itself — how "
            "often the team turns up in it — rather than from its finishing place. In a "
            "bracket where a team can finish second without playing the last match, those two "
            "are not the same question, and the fixture is the one a Pick'ems asks about."
        )
    lines.append("")

    opening = [f for f in out["fixtures"] if f.get("known_sides") == 2]
    if opening:
        lines.append("## The opening round, match by match")
        lines.append("")
        lines.append(
            "Both sides of these fixtures are already known, so these are plain "
            "series probabilities from the rating model — no bracket involved."
        )
        lines.append("")
        lines.append("| Round | Match | Bo | Probability | Date |")
        lines.append("| --- | --- | --: | --- | --- |")
        for f in opening:
            sides = f.get("sides", [])
            if len(sides) < 2:
                continue
            a, b = sides[0], sides[1]
            pa = a["p_win_given_in"]
            lines.append(
                f"| {f['label']} | [{a['team']} vs {b['team']}]({f['url']}) | {f['best_of']} | "
                f"**{a['team']} {_pct(pa)}** / {b['team']} {_pct(1 - pa)} | "
                f"{(f['scheduled_at'] or '')[:16]} |"
            )
        lines.append("")

    later = [f for f in out["fixtures"] if f.get("known_sides") != 2]
    if later:
        lines.append("## Later fixtures: who is likely to be in them")
        lines.append("")
        lines.append(
            "`in` is how often the team reaches this fixture at all; `wins it` is "
            "how often it wins the fixture *given* it got there. The first is "
            "about the bracket, the second about the match."
        )
        lines.append("")
        for f in later:
            sides = f.get("sides", [])[:4]
            if not sides:
                continue
            body = ", ".join(
                f"{s['team']} (in {_pct(s['p_in'])}, wins it {_pct(s['p_win_given_in'])})"
                for s in sides
            )
            lines.append(f"- **{f['label']}** (Bo{f['best_of']}): {body}")
        lines.append("")

    if out["notes"]:
        lines.append("## What the bracket reader had to resolve")
        lines.append("")
        for n in out["notes"]:
            lines.append(f"- {n}")
        lines.append("")

    lines.append("## How to read this, and what it cannot do")
    lines.append("")
    lines.append(
        "- The ratings are fitted only on matches before this event, so nothing "
        "in the table has seen a result it is forecasting.\n"
        "- A slot still being decided by a qualifier enters unrated, at the "
        "model's opening rating and opening uncertainty. Every probability it "
        "appears in is therefore close to a coin flip, which is the model saying "
        "it does not know rather than guessing.\n"
        "- There is no outright market to check these against: vlr publishes one "
        "side of a per-match price and no tournament-winner price at all, so the "
        "only benchmarks are the ones the event backtest uses (a format-only "
        "bracket and a uniform field).\n"
        "- Roster changes between seasons are visible to the model only through "
        "Glicko's rating deviation growing over the off-season, not through who "
        "was actually signed."
    )
    lines.append("")
    return "\n".join(lines)


def write_report(out: dict, directory: str | Path, slug: str) -> dict[str, str]:
    """Markdown plus two CSVs: the teams table and the fixture table."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    md = directory / f"{slug}.md"
    md.write_text(render_markdown(out), encoding="utf-8")
    paths["markdown"] = str(md)

    teams_csv = directory / f"{slug}-teams.csv"
    with teams_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["rank", "team", "team_id", "p_champion", "p_final", "p_top4", "mean_place", "rating", "rd", "matches"]
        )
        for i, t in enumerate(out["teams"], 1):
            w.writerow(
                [i, t["team"], t["team_id"], t["p_champion"], t["p_final"], t["p_top4"],
                 t["mean_place"], t["rating"], t["rd"], t["matches"]]
            )
    paths["teams_csv"] = str(teams_csv)

    fixtures_csv = directory / f"{slug}-fixtures.csv"
    with fixtures_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fixture", "round", "best_of", "scheduled_at", "match_id", "team", "p_in", "p_win", "p_win_given_in"])
        for f in out["fixtures"]:
            for s in f.get("sides", []):
                w.writerow(
                    [f["key"], f["label"], f["best_of"], f["scheduled_at"], f["match_id"],
                     s["team"], s["p_in"], s["p_win"], s["p_win_given_in"]]
                )
    paths["fixtures_csv"] = str(fixtures_csv)

    js = directory / f"{slug}.json"
    js.write_text(json.dumps(out, indent=2), encoding="utf-8")
    paths["json"] = str(js)
    return paths
