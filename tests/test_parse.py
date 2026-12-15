import pytest

from valpred.parse import (
    _match_team_label,
    has_next_page,
    parse_match,
    parse_match_list,
)

MATCH_URL = (
    "/793744/wildcard-vs-shopify-rebellion-black-"
    "vct-2027-america-kickoff-north-america-qualifier-playoffs-lr1"
)


def test_parse_match_list_finds_every_match(results_html):
    stubs = parse_match_list(results_html)
    assert len(stubs) == 50
    assert all(s.match_id > 0 for s in stubs)
    assert all(s.url.startswith("/") for s in stubs)


def test_parse_match_list_fields(results_html):
    first = parse_match_list(results_html)[0]
    assert first.match_id == 793744
    assert first.team1_name == "Wildcard"
    assert first.team2_name == "Shopify Rebellion Black"
    assert (first.team1_score, first.team2_score) == (0, 2)
    assert first.status == "Completed"
    assert first.event_name == (
        "VCT 2027: America Kickoff - North America Qualifier Playoffs"
    )
    assert first.series == "Playoffs – Lower Round 1"


def test_has_next_page(results_html):
    assert has_next_page(results_html, 1) is True


def test_parse_match_header(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    assert match.match_id == 793744
    assert match.scheduled_at == "2026-12-02 20:30:00"
    assert match.status == "final"
    assert match.best_of == 3
    assert match.patch == "Patch 13.10"
    assert match.event_id == 3179
    assert match.event_series == "Playoffs : Lower Round 1"
    assert (match.team1_id, match.team1_name) == (23975, "Wildcard")
    assert (match.team2_id, match.team2_name) == (9353, "Shopify Rebellion Black")
    assert (match.team1_score, match.team2_score, match.winner) == (0, 2, 2)
    assert match.veto_note.startswith("WC ban Lotus")


def test_parse_match_maps(match_html):
    maps = parse_match(match_html, url=MATCH_URL).maps
    assert [m.map_name for m in maps] == ["Abyss", "Bind"]
    assert [m.map_order for m in maps] == [1, 2]
    first = maps[0]
    assert (first.team1_score, first.team2_score, first.winner) == (8, 13, 2)
    assert first.picked_by == 1  # Wildcard picked Abyss
    assert maps[1].picked_by == 2
    assert first.duration_seconds == 46 * 60 + 21
    assert (first.team1_ct_rounds, first.team1_t_rounds) == (6, 2)
    assert first.overtime is False
    assert first.team1_ot_rounds == 0
    # The decider was never played, so it is not recorded.
    assert all(m.winner is not None for m in maps)


def test_parse_match_maps_sum_to_series_score(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    won = [m.winner for m in match.maps]
    assert won.count(1) == match.team1_score
    assert won.count(2) == match.team2_score


def test_parse_match_odds(match_html):
    odds = parse_match(match_html, url=MATCH_URL).odds
    assert {o.book for o in odds} == {"thunderpick", "rainbet"}
    assert all(o.team == 2 for o in odds)  # both books favoured SRB
    assert all(1.0 < o.decimal_odds < 10.0 for o in odds)


def test_team_label_matching():
    assert _match_team_label("SRB", "Wildcard", "Shopify Rebellion Black") == 2
    assert _match_team_label("WC", "Wildcard", "Shopify Rebellion Black") == 1
    assert _match_team_label("G2", "Wildcard", "Shopify Rebellion Black") is None


# -- scoreboards: who played, and how they did -------------------------------


def test_parse_match_reads_both_lineups_per_map_and_for_the_series(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    # Two maps plus the combined tab, five players per team on each.
    assert sorted({p.map_order for p in match.players}) == [0, 1, 2]
    for order in (0, 1, 2):
        for team in (1, 2):
            rows = [p for p in match.players if p.map_order == order and p.team == team]
            assert len(rows) == 5, (order, team)
            assert all(p.player_id is not None for p in rows)


def test_the_combined_scoreboard_is_the_match_lineup(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    lineup = [p for p in match.players if p.map_order == 0 and p.team == 1]
    assert {p.player_name for p in lineup} == {"zerona", "icy", "nerve", "neT", "Spaz"}
    # Everyone on the combined tab played at least one of the maps.
    per_map = {p.player_id for p in match.players if p.map_order > 0 and p.team == 1}
    assert {p.player_id for p in lineup} == per_map


def test_scoreboard_statistics_are_the_both_sides_figures(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    (row,) = [
        p
        for p in match.players
        if p.map_order == 1 and p.player_name == "zerona"
    ]
    # vlr prints each number three times (both sides, attack, defence); the
    # stored one is the whole-map figure, 1.24 rather than 0.81 or 1.56.
    assert row.rating2 == pytest.approx(1.24)
    assert (row.kills, row.deaths, row.assists) == (19, 16, 7)
    assert row.kd_diff == 3
    assert row.acs == pytest.approx(240.0)
    assert row.adr == pytest.approx(150.0)
    assert row.kast_pct == pytest.approx(76.0)
    assert row.hs_pct == pytest.approx(30.0)
    assert (row.first_kills, row.first_deaths, row.fk_diff) == (3, 3, 0)
    assert row.agents == "sova"
    assert row.team_tag == "WC"


def test_the_combined_tab_lists_every_agent_played(match_html):
    match = parse_match(match_html, url=MATCH_URL)
    (row,) = [p for p in match.players if p.map_order == 0 and p.player_name == "icy"]
    assert row.agents == "waylay, yoru"


def test_a_page_with_no_scoreboard_yields_no_players():
    html = '<div class="match-header"><a class="match-header-link"></a></div>'
    match = parse_match(html, match_id=1)
    assert match.players == []
