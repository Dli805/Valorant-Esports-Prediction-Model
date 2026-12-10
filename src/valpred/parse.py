"""Parsers that turn vlr.gg HTML into the records in :mod:`valpred.models`.

The selectors here follow vlr's markup as of December 2026. Parsing is
deliberately forgiving: a field vlr does not publish for a given match comes
back as None rather than raising, so one odd match cannot stop a backfill.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Iterable, Iterator, Optional

from bs4 import BeautifulSoup

from .models import EventStub, Match, MapResult, MatchStub, Odds, PlayerStat

log = logging.getLogger(__name__)

MATCH_ID_RE = re.compile(r"^/(\d+)/")
EVENT_LIST_ID_RE = re.compile(r"^/event/(\d+)/")
# "Sat, May 24, 2025" as printed above each day's matches on an event page.
DATE_HEADER_RE = re.compile(
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),\s*(\d{4})"
)
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
}
EVENT_ID_RE = re.compile(r"/event/(\d+)/")
TEAM_ID_RE = re.compile(r"/team/(\d+)/")
BO_RE = re.compile(r"\bBo(\d+)\b", re.IGNORECASE)
DURATION_RE = re.compile(r"^(\d+):(\d{2})$")
PLAYER_ID_RE = re.compile(r"/player/(\d+)/")


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def _text(node) -> str:
    if node is None:
        return ""
    text = " ".join(node.get_text(" ", strip=True).split())
    # vlr writes stage labels as "Playoffs \u2013Lower Round 1"; even out the dash.
    return re.sub(r"\s*([\u2013\u2014])\s*", r" \1 ", text).strip()


def _int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip()
    if not re.fullmatch(r"-?\d+", value):
        return None
    return int(value)


def _match_id_from_href(href: str) -> Optional[int]:
    m = MATCH_ID_RE.match(href or "")
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# match list pages: /matches, /matches/results
# ---------------------------------------------------------------------------


def parse_match_list(html: str) -> list[MatchStub]:
    """Parse /matches or /matches/results into match stubs."""
    soup = _soup(html)
    stubs: list[MatchStub] = []
    for item in soup.select("a.match-item"):
        href = item.get("href", "")
        match_id = _match_id_from_href(href)
        if match_id is None:
            continue

        names = [_text(n) for n in item.select(".match-item-vs-team-name")]
        scores = [_text(n) for n in item.select(".match-item-vs-team-score")]
        event_node = item.select_one(".match-item-event")
        series_node = item.select_one(".match-item-event-series")
        series = _text(series_node)
        event_name = _text(event_node)
        if series and event_name.startswith(series):
            event_name = event_name[len(series) :].strip()

        stubs.append(
            MatchStub(
                match_id=match_id,
                url=href,
                event_name=event_name or None,
                series=series or None,
                status=_text(item.select_one(".ml-status")) or None,
                team1_name=names[0] if len(names) > 0 else None,
                team2_name=names[1] if len(names) > 1 else None,
                team1_score=_int(scores[0]) if len(scores) > 0 else None,
                team2_score=_int(scores[1]) if len(scores) > 1 else None,
            )
        )
    return stubs


def _parse_date_header(text: str) -> Optional[str]:
    """"Sat, May 24, 2025" -> "2025-05-24". None if there is no date in it."""
    m = DATE_HEADER_RE.search(text or "")
    if not m:
        return None
    month = MONTHS[m.group(1)]
    return f"{int(m.group(3)):04d}-{month:02d}-{int(m.group(2)):02d}"


def parse_event_match_list(html: str) -> list[MatchStub]:
    """Parse an event's /event/matches/<id> page into dated match stubs.

    An event page groups its matches under a date header per playing day, so
    each stub comes back with the day it was played. The backfill uses that to
    decide whether a match is inside the training window before downloading it.
    """
    soup = _soup(html)
    stubs: list[MatchStub] = []
    current_date: Optional[str] = None
    # Walk the page in document order so every match keeps the last date header
    # seen above it.
    for node in soup.select("div.wf-label.mod-large, a.match-item"):
        classes = node.get("class") or []
        if "wf-label" in classes:
            date = _parse_date_header(_text(node))
            if date:
                current_date = date
            continue
        for stub in parse_match_list(str(node)):
            stub.date = current_date
            stubs.append(stub)
    return stubs


# ---------------------------------------------------------------------------
# event list pages: /events, /events/?page=N
# ---------------------------------------------------------------------------


def parse_event_list(html: str) -> list[EventStub]:
    """Parse /events into event stubs, in the order vlr lists them.

    vlr orders event listings by date, newest first, and does not print the
    year on this page - only "Sep 12 - Oct 5". The year comes from the event's
    own matches page, which the backfill has to read anyway.
    """
    soup = _soup(html)
    events: list[EventStub] = []
    seen: set[int] = set()
    for item in soup.select("a.event-item"):
        href = item.get("href", "")
        m = EVENT_LIST_ID_RE.match(href)
        if not m:
            continue
        event_id = int(m.group(1))
        if event_id in seen:
            continue
        seen.add(event_id)
        flag = item.select_one(".mod-location i.flag")
        region = None
        if flag is not None:
            region = next(
                (c[4:] for c in (flag.get("class") or []) if c.startswith("mod-")), None
            )
        events.append(
            EventStub(
                event_id=event_id,
                url=href,
                name=_text(item.select_one(".event-item-title")) or None,
                status=_text(item.select_one(".event-item-desc-item-status")) or None,
                prize=_desc_item_value(item, "mod-prize"),
                dates=_desc_item_value(item, "mod-dates"),
                region=region,
            )
        )
    return events


def event_season(name: Optional[str]) -> Optional[int]:
    """The season an event name belongs to, e.g. "VCT 2027: EMEA Kickoff" -> 2027.

    This is not the same as when the matches were played: the 2027 season's
    Kickoff qualifiers are played in late 2026. The training window is a
    *season* window, so the season label is what the backfill filters on.
    """
    m = re.search(r"\b(20\d{2})\b", name or "")
    return int(m.group(1)) if m else None


def _desc_item_value(item, modifier: str) -> Optional[str]:
    """Read one of an event card's labelled fields (prize pool, dates, ...)."""
    node = item.select_one(f".event-item-desc-item.{modifier}")
    if node is None:
        return None
    label = node.select_one(".event-item-desc-item-label")
    text = _text(node)
    if label is not None:
        label_text = _text(label)
        if label_text and text.endswith(label_text):
            text = text[: -len(label_text)].strip()
    return text or None


def has_next_page(html: str, current_page: int) -> bool:
    """True if vlr's pagination offers a page after ``current_page``."""
    soup = _soup(html)
    for link in soup.select("a.btn.mod-page, a.mod-page"):
        page = _int(_text(link))
        if page is not None and page > current_page:
            return True
    return False


# ---------------------------------------------------------------------------
# match pages: /<id>/<slug>
# ---------------------------------------------------------------------------


def _parse_header_scores(header) -> tuple[Optional[int], Optional[int]]:
    score_node = header.select_one(".match-header-vs-score .sp-hide")
    if score_node is None:
        return None, None
    parts = [
        _int(_text(s))
        for s in score_node.select(
            ".match-header-vs-score-winner, .match-header-vs-score-loser"
        )
    ]
    classes = [
        "winner" if "match-header-vs-score-winner" in (s.get("class") or []) else "loser"
        for s in score_node.select(
            ".match-header-vs-score-winner, .match-header-vs-score-loser"
        )
    ]
    if len(parts) != 2:
        return None, None
    # vlr prints the scores in team order, tagging which one won.
    del classes
    return parts[0], parts[1]


def _parse_status(header) -> Optional[str]:
    for note in header.select(".match-header-vs-note"):
        text = _text(note).lower()
        if text in {"final", "live", "upcoming"}:
            return text
    return None


def _parse_best_of(header) -> Optional[int]:
    for note in header.select(".match-header-vs-note"):
        m = BO_RE.search(_text(note))
        if m:
            return int(m.group(1))
    return None


def _parse_duration(text: str) -> Optional[int]:
    m = DURATION_RE.match(text.strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def _parse_map_block(block, match_id: int, order: int) -> Optional[MapResult]:
    header = block.select_one(".vm-stats-game-header")
    if header is None:
        return None

    map_name_node = header.select_one(".map-name") or header.select_one(".map")
    map_name = _text(map_name_node)
    # The map name cell also carries a "PICK" tag and sometimes the duration.
    map_name = re.sub(r"\b(PICK|pick)\b", "", map_name).strip()
    map_name = map_name.split("  ")[0].strip()
    if not map_name or map_name.lower() in {"tbd", "n/a"}:
        return None

    teams = header.select(".team")
    scores: list[Optional[int]] = []
    ct_t: list[tuple[Optional[int], Optional[int]]] = []
    for team in teams[:2]:
        scores.append(_int(_text(team.select_one(".score"))))
        ct = _int(_text(team.select_one("span.mod-ct")))
        t = _int(_text(team.select_one("span.mod-t")))
        ct_t.append((ct, t))
    while len(scores) < 2:
        scores.append(None)
    while len(ct_t) < 2:
        ct_t.append((None, None))

    winner: Optional[int] = None
    if scores[0] is not None and scores[1] is not None and scores[0] != scores[1]:
        winner = 1 if scores[0] > scores[1] else 2

    picked_by: Optional[int] = None
    pick_tag = header.select_one(".picked")
    if pick_tag is not None:
        classes = pick_tag.get("class") or []
        if "mod-1" in classes:
            picked_by = 1
        elif "mod-2" in classes:
            picked_by = 2

    duration = _parse_duration(_text(header.select_one(".map-duration")))

    game_id = _int(block.get("data-game-id"))
    ot: list[Optional[int]] = []
    for score, (ct, t) in zip(scores, ct_t):
        if score is None or ct is None or t is None:
            ot.append(None)
        else:
            ot.append(max(0, score - ct - t))
    overtime = None
    if scores[0] is not None and scores[1] is not None:
        overtime = max(scores[0], scores[1]) > 13

    return MapResult(
        game_id=game_id,
        match_id=match_id,
        map_order=order,
        map_name=map_name,
        team1_score=scores[0],
        team2_score=scores[1],
        winner=winner,
        picked_by=picked_by,
        duration_seconds=duration,
        team1_ct_rounds=ct_t[0][0],
        team1_t_rounds=ct_t[0][1],
        team2_ct_rounds=ct_t[1][0],
        team2_t_rounds=ct_t[1][1],
        team1_ot_rounds=ot[0] if len(ot) > 0 else None,
        team2_ot_rounds=ot[1] if len(ot) > 1 else None,
        overtime=overtime,
    )


def _iter_odds(soup, match_id: int, team1_name: str, team2_name: str) -> Iterator[Odds]:
    for item in soup.select("a.match-bet-item"):
        book_img = item.select_one("img")
        book = ""
        if book_img is not None:
            src = book_img.get("src", "")
            book = re.sub(r".*/|\.png$|\.svg$", "", src)
        odds_nodes = item.select(".match-bet-item-return-short .match-bet-item-odds")
        team_nodes = item.select(".match-bet-item-return-short .match-bet-item-teamzzz")
        if not odds_nodes or not team_nodes:
            continue
        try:
            decimal_odds = float(_text(odds_nodes[0]))
        except ValueError:
            continue
        label = _text(team_nodes[0])
        team = _match_team_label(label, team1_name, team2_name)
        if team is None:
            continue
        yield Odds(match_id=match_id, book=book or "unknown", team=team, decimal_odds=decimal_odds)


def _match_team_label(label: str, team1_name: str, team2_name: str) -> Optional[int]:
    """Map a bookmaker's short team label ("SRB") onto team 1 or team 2."""
    label = label.strip().lower()
    if not label:
        return None
    for index, name in ((1, team1_name), (2, team2_name)):
        name = (name or "").strip().lower()
        if not name:
            continue
        if label == name or name.startswith(label) or label in name:
            return index
    # Fall back to initials: "Shopify Rebellion Black" -> "srb"
    for index, name in ((1, team1_name), (2, team2_name)):
        initials = "".join(word[0] for word in (name or "").split() if word).lower()
        if initials and initials == label:
            return index
    # Last resort, for abbreviations of a single word: "Wildcard" -> "wc".
    subsequence_hits = [
        index
        for index, name in ((1, team1_name), (2, team2_name))
        if _is_subsequence(label, (name or "").lower())
    ]
    if len(subsequence_hits) == 1:
        return subsequence_hits[0]
    return None


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(char in it for char in needle)


# ---------------------------------------------------------------------------
# scoreboards: who actually played, and how they did
# ---------------------------------------------------------------------------
#
# Every match page already carries the lineups - we download the page for the
# map scores anyway, so rosters cost no extra requests. vlr lays each
# scoreboard out as two ``.ovw-table`` blocks per game tab, team 1 then team 2,
# with one ``.ovw-row`` per player and the statistic in each cell's
# ``data-col``. Each number is printed three times, for both sides and for
# attack and defence separately; ``.side.mod-both`` is the whole-map figure,
# which is the one stored.


def _cell_value(row, col: str) -> Optional[str]:
    """The both-sides figure in a scoreboard cell, by its ``data-col`` name."""
    node = row.select_one(f".ovw-cell[data-col='{col}'], .ovw-kda-stat[data-col='{col}']")
    if node is None:
        return None
    both = node.select_one("span.side.mod-both")
    text = _text(both if both is not None else node)
    return text or None


def _num(value: Optional[str]) -> Optional[float]:
    """A scoreboard number: "+13", "76%", "1.24" -> 13.0, 76.0, 1.24."""
    if value is None:
        return None
    text = value.strip().replace("%", "").replace("+", "")
    # vlr prints a real minus sign in some columns.
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    try:
        return float(text)
    except ValueError:
        return None


def _as_int(value: Optional[float]) -> Optional[int]:
    return None if value is None else int(round(value))


def _parse_player_row(row, match_id: int, map_order: int, team: int) -> Optional[PlayerStat]:
    name_node = row.select_one(".ovw-player-name")
    if name_node is None:
        return None
    link = row.select_one("a[href*='/player/']")
    player_id = None
    if link is not None:
        m = PLAYER_ID_RE.search(link.get("href", ""))
        player_id = int(m.group(1)) if m else None
    agents = [
        (img.get("alt") or img.get("title") or "").strip()
        for img in row.select(".ovw-agents img")
    ]
    tag_node = row.select_one(".ovw-player-tag")
    return PlayerStat(
        match_id=match_id,
        map_order=map_order,
        team=team,
        player_id=player_id,
        player_name=_text(name_node) or None,
        team_tag=_text(tag_node) or None,
        agents=", ".join(a for a in agents if a) or None,
        rating2=_num(_cell_value(row, "rating2")),
        acs=_num(_cell_value(row, "acs")),
        kills=_as_int(_num(_cell_value(row, "kills"))),
        deaths=_as_int(_num(_cell_value(row, "deaths"))),
        assists=_as_int(_num(_cell_value(row, "assists"))),
        kd_diff=_as_int(_num(_cell_value(row, "kd-diff"))),
        kast_pct=_num(_cell_value(row, "kast")),
        adr=_num(_cell_value(row, "adr")),
        hs_pct=_num(_cell_value(row, "hsp")),
        first_kills=_as_int(_num(_cell_value(row, "fb"))),
        first_deaths=_as_int(_num(_cell_value(row, "fd"))),
        fk_diff=_as_int(_num(_cell_value(row, "fk-diff"))),
    )


def parse_scoreboard(block, match_id: int, map_order: int) -> list[PlayerStat]:
    """Both teams' player rows from one game tab of a match page.

    The two tables appear in team order, so the first is team 1 and the second
    is team 2. A tab with neither table (an unplayed map, or an old page vlr
    never published a scoreboard for) gives an empty list rather than raising.
    """
    out: list[PlayerStat] = []
    for index, table in enumerate(block.select(".ovw-table")[:2]):
        team = index + 1
        for row in table.select(".ovw-row"):
            if "mod-head" in (row.get("class") or []):
                continue
            stat = _parse_player_row(row, match_id, map_order, team)
            if stat is not None and (stat.player_id is not None or stat.player_name):
                out.append(stat)
    return out


def dedupe_players(stats: Iterable[PlayerStat]) -> list[PlayerStat]:
    """Drop repeated (map, team, player) rows, keeping the first of each.

    vlr occasionally repeats a scoreboard inside a tab (the sortable table is
    rendered twice on some older pages), and the storage key is
    (match, map, team, player), so the duplicates would collide.
    """
    seen: set[tuple] = set()
    out = []
    for s in stats:
        key = (s.map_order, s.team, s.player_id, s.player_name)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def parse_match(html: str, match_id: Optional[int] = None, url: str = "") -> Match:
    """Parse a vlr match page into a :class:`~valpred.models.Match`."""
    soup = _soup(html)
    header = soup.select_one(".match-header")
    if header is None:
        raise ValueError("no .match-header on page: not a vlr match page?")

    if match_id is None:
        match_id = _match_id_from_href(url)
    if match_id is None:
        tab = soup.select_one("[data-match-id]")
        match_id = _int(tab.get("data-match-id")) if tab else None
    if match_id is None:
        raise ValueError("could not determine match id")

    event_link = header.select_one("a.match-header-event")
    event_id = None
    event_name = None
    event_series = None
    if event_link is not None:
        m = EVENT_ID_RE.search(event_link.get("href", ""))
        event_id = int(m.group(1)) if m else None
        series_node = event_link.select_one(".match-header-event-series")
        event_series = _text(series_node) or None
        full = _text(event_link)
        if event_series and full.endswith(event_series):
            full = full[: -len(event_series)].strip()
        event_name = full or None

    date_node = header.select_one(".match-header-date .moment-tz-convert")
    scheduled_at = date_node.get("data-utc-ts") if date_node else None

    patch = None
    for node in header.select(".match-header-date div"):
        text = _text(node)
        if text.lower().startswith("patch"):
            patch = text
            break

    team_links = header.select("a.match-header-link")
    team_ids: list[Optional[int]] = []
    team_names: list[Optional[str]] = []
    for link in team_links[:2]:
        m = TEAM_ID_RE.search(link.get("href", ""))
        team_ids.append(int(m.group(1)) if m else None)
        team_names.append(_text(link.select_one(".wf-title-med")) or None)
    while len(team_ids) < 2:
        team_ids.append(None)
        team_names.append(None)

    score1, score2 = _parse_header_scores(header)
    winner = None
    if score1 is not None and score2 is not None and score1 != score2:
        winner = 1 if score1 > score2 else 2

    veto_node = header.select_one(".match-header-note")
    match = Match(
        match_id=match_id,
        url=url or (f"/{match_id}/"),
        scheduled_at=scheduled_at,
        status=_parse_status(header) or ("upcoming" if score1 is None else None),
        best_of=_parse_best_of(header),
        patch=patch,
        event_id=event_id,
        event_name=event_name,
        event_series=event_series,
        team1_id=team_ids[0],
        team1_name=team_names[0],
        team2_id=team_ids[1],
        team2_name=team_names[1],
        team1_score=score1,
        team2_score=score2,
        winner=winner,
        veto_note=_text(veto_node) or None,
    )

    order = 0
    players: list[PlayerStat] = []
    for block in soup.select(".vm-stats-game"):
        if (block.get("data-game-id") or "") == "all":
            # The combined tab: one row per player for the whole series, which
            # is the match lineup. Stored as map_order 0.
            players.extend(parse_scoreboard(block, match_id, 0))
            continue
        order += 1
        map_result = _parse_map_block(block, match_id, order)
        if map_result is None:
            order -= 1
            continue
        match.maps.append(map_result)
        players.extend(parse_scoreboard(block, match_id, order))
    if not any(p.map_order == 0 for p in players) and players:
        # A Bo1 has no "All Maps" tab, so map 1's scoreboard *is* the lineup.
        players.extend(
            replace(p, map_order=0) for p in players if p.map_order == 1
        )
    match.players = dedupe_players(players)

    match.odds = list(
        _iter_odds(soup, match_id, match.team1_name or "", match.team2_name or "")
    )
    return match
