import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carryover import maps, scout, site, utility


def _spot(by_comp=None, by_patch=None, players=None):
    return utility.Spot(
        agent="cypher",
        ability="trapwire",
        x=100,
        y=200,
        rounds=12,
        of_rounds=20,
        callout="A Site",
        players=players or ["Cypher Player"],
        bands={"0-20 s": 1.0},
        series=2,
        points=np.array([[100, 200]]),
        by_comp=by_comp or {},
        by_patch=by_patch or {},
    )


def _report(kicker="Opponent scouting", self_scout=False, by_comp=None, by_patch=None):
    own = _spot(by_comp=by_comp, by_patch=by_patch)
    league = _spot(by_comp={"league|only": [2, 4]}, by_patch={"1.0": [2, 4]})
    return scout.Report(
        kicker=kicker,
        title="Cloud9",
        subtitle="Haven, defense side.",
        map_name="haven",
        items=[scout.Item(1, own, "own"), scout.Item(2, league, "league")],
        agents=[{"agent": "cypher", "rounds": 20, "series": 2, "players": "Cypher Player"}],
        kpis=[],
        lead="Prepare for Trapwire.",
        lead_note="",
        side="defender",
        self_scout=self_scout,
    )


def _patch_render(monkeypatch):
    monkeypatch.setattr(maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(maps, "callouts", lambda map_name: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: np.zeros((maps.GRID, maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))


class _Rows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "div" and "row" in attributes.get("class", "").split():
            self.rows.append(attributes)


def _filter_values(page, name):
    match = re.search(
        rf'<label class="fsel"><span>{re.escape(name)}</span><select data-f="[^"]+">(.*?)</select>',
        page,
    )
    if not match:
        return None
    return re.findall(r'<option value="([^"]*)">', match.group(1))


def test_op_bands_counts_time_boundaries_and_ignores_missing_values():
    bands = utility.op_bands(pd.Series([5, 10, 25, 50]))

    assert bands == {"0-20 s": 0.5, "20-40 s": 0.25, "40 s+": 0.25}
    assert sum(bands.values()) == pytest.approx(1.0)
    assert utility.op_bands(pd.Series([20, 40, np.nan])) == {
        "0-20 s": 0.0,
        "20-40 s": 0.5,
        "40 s+": 0.5,
    }
    assert utility.op_bands(pd.Series(dtype=float)) == {}


def test_bands_text_formats_all_operator_time_bands():
    assert scout._bands_text({"0-20 s": 0.5, "20-40 s": 0.25, "40 s+": 0.25}) == (
        "50% in 0-20 s · 25% in 20-40 s · 25% after 40 s"
    )
    assert scout._bands_text({}) == ""


def test_op_lead_summarizes_holder_bands_and_most_repeated_angle():
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=5, rounds=3, opening=2, t_med=8,
        players=["Holder"], x=100, y=0, vx=900, vy=0,
    )
    profile = utility.OpProfile(
        holders=[{"name": "Holder", "op_rounds": 4, "rounds": 8, "kills": utility.OP_PCT_KILLS,
                  "bands": {"0-20 s": 0.5, "20-40 s": 0.25, "40 s+": 0.25}}],
        spots=[], league_share=0.2, rounds=8, angles=[angle],
    )

    lead = scout.op_lead(profile)

    assert lead.startswith("Holder holds the Operator in 4 of 8 rounds (50%)")
    assert "50% of the kills come in the first 20 s" in lead
    assert "25% between 20 and 40 s" in lead
    assert "Most repeated angle: A Sewer → A Lobby, 5 kills in 3 rounds" in lead


def test_op_lead_omits_timing_below_kill_threshold_and_handles_empty_profiles():
    profile = utility.OpProfile(
        holders=[{"name": "Holder", "op_rounds": 2, "rounds": 5, "kills": utility.OP_MIN_KILLS - 1,
                  "bands": {"0-20 s": 1.0}}],
        spots=[], league_share=0.2, rounds=5,
    )

    assert "first 20 s" not in scout.op_lead(profile)
    assert scout.op_lead(None) == ""
    assert scout.op_lead(utility.OpProfile(holders=[], spots=[], league_share=0, rounds=0)) == ""


def _games_meta():
    return pd.DataFrame(
        [
            ("g-map1", "s1", 1, "2026-09-01", "9.0", "rival1", "Rival One", "own", "Cloud9"),
            ("g-map2", "s2", 2, "2026-09-01", "9.0", "own", "Cloud9", "rival2", "Rival Two"),
            ("g-latest", "s3", 1, "2026-09-02", "9.1", "own", "Cloud9", "rival3", "X"),
        ],
        columns=["game_id", "series_id", "game_number", "date", "patch", "team1_id", "team1_name",
                 "team2_id", "team2_name"],
    ).set_index("game_id")


def test_vod_orders_games_limits_results_and_deduplicates_rounds(monkeypatch):
    monkeypatch.setattr(utility, "games_meta", _games_meta)
    rounds = pd.DataFrame(
        [
            ("g-latest", "own", 5), ("g-latest", "own", 1), ("g-latest", "own", 2),
            ("g-latest", "own", 2), ("g-map2", "own", 4), ("g-map2", "own", 3),
            ("g-map1", "own", 7), ("g-missing", "own", 1),
        ],
        columns=["game_id", "own_team", "round"],
    )

    all_games = utility._vod(rounds, top=10)

    assert [(game["date"], game["map_no"]) for game in all_games] == [
        ("2026-09-02", 1), ("2026-09-01", 2), ("2026-09-01", 1)
    ]
    assert all_games[0]["vs"] == "X"
    assert all_games[1]["vs"] == "Rival Two"
    assert all_games[2]["vs"] == "Rival One"
    assert all_games[0]["rounds"] == [1, 2, 5]
    assert len(utility._vod(rounds, top=2)) == 2


def test_vod_text_formats_plural_and_singular_rounds():
    assert scout._vod_text({"date": "2026-09-01", "map_no": 1, "vs": "X", "rounds": [1, 2, 5]}) == (
        "1 Sep 2026, map 1 vs X: rounds 1, 2, 5"
    )
    assert scout._vod_text({"date": "2026-09-01", "map_no": 2, "vs": "X", "rounds": [3]}) == (
        "1 Sep 2026, map 2 vs X: round 3"
    )


def test_context_uses_each_teams_sorted_composition_and_game_patch(monkeypatch):
    monkeypatch.setattr(
        utility,
        "games_meta",
        lambda: pd.DataFrame({"patch": {"g1": "9.0"}}),
    )
    rows = []
    for team, players in (("blue", [("p1", "jett"), ("p2", "cypher")]),
                          ("red", [("p3", "raze"), ("p4", "sage")])):
        for round_no in (1, 2):
            rows.extend(("g1", player, team, agent) for player, agent in players)
    rounds = pd.DataFrame(rows, columns=["game_id", "player_id", "team_id", "agent"])

    context = utility._context(rounds)

    assert set(context["comp"]) == {"cypher|jett", "raze|sage"}
    assert set(context["patch"]) == {"9.0"}
    assert set(context.loc[context.own_team == "blue", "comp"]) == {"cypher|jett"}
    assert set(context.loc[context.own_team == "red", "comp"]) == {"raze|sage"}
    assert len(context) == 4


def test_spots_aggregate_synthetic_composition_and_patch_counts(monkeypatch):
    meta = _games_meta().loc[["g-map1", "g-map2"]].copy()
    meta.loc["g-map2", "patch"] = "9.1"
    monkeypatch.setattr(utility, "games_meta", lambda: meta)
    monkeypatch.setattr(utility, "player_names", lambda: {})
    monkeypatch.setattr(maps, "callout", lambda map_name, x, y, toward=False: "Test")
    rounds, casts = [], []
    games = [("g-map1", "s1", ("cypher", "jett")), ("g-map2", "s2", ("cypher", "raze"))]
    for game_id, series_id, agents in games:
        players = [(f"{game_id}-blue-{agent}", agent) for agent in agents]
        for round_no in (1, 2, 3):
            for player_id, agent in players:
                rounds.append((series_id, game_id, round_no, player_id, "blue", agent))
                if agent == "cypher":
                    casts.append((series_id, game_id, round_no, player_id, agent, "trapwire", 10, 100, 200))
    rounds_df = pd.DataFrame(
        rounds, columns=["series_id", "game_id", "round", "player_id", "team_id", "agent"]
    )
    casts_df = pd.DataFrame(
        casts, columns=["series_id", "game_id", "round", "player_id", "agent", "ability", "t", "x", "y"]
    )
    casts_df.attrs["map"] = "synthetic"

    spot, = utility.spots(casts_df, rounds_df, min_rounds=3)

    assert spot.by_comp == {"cypher|jett": [3, 3], "cypher|raze": [3, 3]}
    assert spot.by_patch == {"9.0": [3, 3], "9.1": [3, 3]}


def test_render_composition_patch_filters_and_row_attributes(monkeypatch):
    _patch_render(monkeypatch)
    comps = {"a|b": [3, 4], "a|c": [1, 2]}
    patches = {"9.0": [3, 4], "9.1": [1, 2]}

    page = scout.render(_report(by_comp=comps, by_patch=patches))

    comp_values = _filter_values(page, "Composition")
    assert comp_values is not None
    assert set(comp_values) == {"", "a|b", "a|c"}
    assert set(_filter_values(page, "Patch")) == {"", "9.0", "9.1"}
    parser = _Rows()
    parser.feed(page)
    own_row, league_row = parser.rows
    assert json.loads(own_row["data-comp"]) == comps
    assert json.loads(own_row["data-patch"]) == patches
    assert "data-comp" not in league_row
    assert json.loads(league_row["data-patch"]) == {"1.0": [2, 4]}
    assert json.loads(league_row["data-buy"]) == {}

def test_new_roster_hides_composition_filter_and_one_patch_hides_patch_filter(monkeypatch):
    _patch_render(monkeypatch)
    report = _report(kicker="New roster scouting", by_comp={"a|b": [3, 4], "a|c": [1, 2]},
                     by_patch={"9.0": [3, 4]})

    page = scout.render(report)

    assert _filter_values(page, "Composition") is None
    assert _filter_values(page, "Patch") is None


def test_self_scout_changes_rendered_and_assistant_counter_wording(monkeypatch):
    _patch_render(monkeypatch)
    self_report = _report(self_scout=True)
    self_page = scout.render(self_report)
    self_facts = scout.facts(self_report)
    own_line = next(line for line in self_facts["lines"] if line.startswith("[1]"))

    assert "What an opponent may try:" in self_page
    assert "Counter idea:" not in self_page
    assert "What an opponent may try" in own_line
    assert "Counter idea" not in own_line

    regular_report = _report(self_scout=False)
    regular_page = scout.render(regular_report)
    regular_line = next(line for line in scout.facts(regular_report)["lines"] if line.startswith("[1]"))
    assert "Counter idea:" in regular_page
    assert "What an opponent may try:" not in regular_page
    assert "Counter idea" in regular_line


def test_team_report_preserves_the_self_scout_flag(monkeypatch):
    rounds = pd.DataFrame({"series_id": ["s1"], "date": ["2026-09-01"]})
    monkeypatch.setattr(utility, "team_names", lambda: {"79": "Cloud9"})
    monkeypatch.setattr(utility, "scope", lambda *args, **kwargs: (pd.DataFrame(), rounds))
    monkeypatch.setattr(utility, "spots", lambda *args, **kwargs: [])
    monkeypatch.setattr(utility, "thrown_scope", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(scout, "_league_layer", lambda *args, **kwargs: ([], pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(scout, "_league_rounds", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(scout, "_lead", lambda *args, **kwargs: ("Expect their setup.", ""))
    monkeypatch.setattr(scout, "_rounds", lambda pr: 1)
    monkeypatch.setattr(scout, "_span", lambda pr: "one synthetic date")
    monkeypatch.setattr(scout, "_agents", lambda pr, own: [])
    monkeypatch.setattr(scout, "_team_tactical_sections", lambda *args: ({"total": 0, "top": [], "stacked": {}}, None))
    monkeypatch.setattr(scout, "_team_review_sections", lambda *args: ({"players": [], "left_out": 0, "league": {}},
                                                                         {"rounds": 0, "won": 0, "plants": {},
                                                                          "formations": {}, "after_won": {"rounds": 0, "buys": {}},
                                                                          "after_lost": {"rounds": 0, "buys": {}}}))
    monkeypatch.setattr(scout, "_team_anti_strat_sections", lambda *args, **kwargs: (None, None, {"rows": [], "missing": []}))
    monkeypatch.setattr(scout, "_trust", lambda **kwargs: [])
    monkeypatch.setattr(scout, "_evidence", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        utility,
        "operator_profile",
        lambda *args, **kwargs: utility.OpProfile(holders=[], spots=[], league_share=0, rounds=0),
    )

    report = scout.team_report("79", "haven", self_scout=True)

    assert report.self_scout is True
    assert report.kicker == "Self-scouting"
    assert report.lead == "Opponents can expect their setup."


def test_site_menu_separates_team_and_self_entries_for_same_team(monkeypatch, tmp_path):
    monkeypatch.setattr(site.backtest, "bt_path", lambda side: tmp_path / f"missing-{side}.parquet")
    entries = [
        {"kind": "team", "side": "defender", "slug": "team-cloud9-haven", "team_id": "79",
         "team": "Cloud9", "map": "haven", "after": "2026-01-01", "rounds": 40,
         "latest": "2026-09-01", "players": ["Player"]},
        {"kind": "self", "side": "defender", "slug": "self-cloud9-haven", "team_id": "79",
         "team": "Cloud9", "map": "haven", "after": "2026-01-01", "rounds": 40,
         "latest": "2026-09-01", "players": ["Player"]},
    ]

    menu = site._menu(entries)

    assert menu["teams"]["79"]["maps"]["haven"]["defense"]["slug"] == "team-cloud9-haven"
    assert menu["self"]["79"]["maps"]["haven"]["defense"]["slug"] == "self-cloud9-haven"


def test_self_team_slugs_match_the_assistant_slug_pattern():
    assert site.SELF_TEAMS == {"79": "Cloud9", "3429": "Cloud9 GC"}
    ask_js = Path(__file__).resolve().parents[1] / "web" / "api" / "ask.js"
    source = ask_js.read_text(encoding="utf-8")
    match = re.search(r"\bconst\s+SLUG\s*=\s*/(.+?)/;", source)
    assert match is not None
    slug_pattern = re.compile(match.group(1))

    self_slugs = [site._slug("self", team_id, "haven") + suffix
                  for team_id in site.SELF_TEAMS for suffix in ("", "-attack")]
    assert all(slug.startswith("self-") for slug in self_slugs)
    assert all(slug_pattern.fullmatch(slug) for slug in self_slugs)


def test_operator_bands_are_unbroken_html_parts_without_changing_text(monkeypatch):
    _patch_render(monkeypatch)
    bands = {"0-20 s": 0.5, "20-40 s": 0.25, "40 s+": 0.25}
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=utility.OP_PCT_KILLS, rounds=2, opening=1, t_med=8,
        players=["Holder"], x=10, y=20, vx=80, vy=20, bands=bands,
    )
    report = _report()
    report.op = utility.OpProfile(
        holders=[{"name": "Holder", "agents": ["jett"], "op_rounds": 4, "rounds": 8,
                  "kills": utility.OP_PCT_KILLS,
                  "opening": 1, "t_med": 8, "bands": bands}],
        spots=[], league_share=0.2, rounds=20, angles=[angle],
    )

    page = scout.render(report)

    assert scout._bands_text(bands) == "50% in 0-20 s · 25% in 20-40 s · 25% after 40 s"
    expected = ('<span class="bandpart">50% in 0-20 s</span> · '
                '<span class="bandpart">25% in 20-40 s</span> · '
                '<span class="bandpart">25% after 40 s</span>')
    assert page.count(expected) == 2
    assert ".bandpart { white-space:nowrap; }" in page


def test_report_print_control_is_hidden_only_inside_the_coach_frame(monkeypatch):
    _patch_render(monkeypatch)

    standalone = scout.render(_report())
    embedded = scout.render(_report(), embedded=True)

    assert '<button type="button" class="print"' in standalone
    assert 'if (window.self !== window.top) document.querySelectorAll(\'.print\').forEach(b => b.hidden = true);' in standalone
    assert '<body class="embedded">' in embedded


def test_coach_layout_has_persisted_howto_sticky_actions_and_phone_rules():
    page = site.index_page({})

    assert '<h1>Your opponent changed players? See where they will set up, and who holds the Operator.</h1>' in page
    assert ("Pick an opponent, a side and a map: for a new roster the report is read from each player's previous teams, "
            "with the league's usual set-ups beside it and how far to trust them.") in page
    assert '<details class="howto" open>' in page
    assert '<summary>How it works, in three steps</summary>' in page
    assert 'const HOWTO_KEY = "carryover-howto"' in page
    assert 'if (localStorage.getItem(HOWTO_KEY) === "closed") howto.open = false;' in page
    assert 'if (write) closeHowto();' in page
    assert 'class="reportbar"' in page and 'id="reportlabel"' in page
    assert 'id="copy">Copy link</button>' in page
    assert 'id="reportprint">Print or save PDF</button>' in page
    assert 'id="askbar"' in page and 'id="askopen"' not in page
    assert ".reportbar { position:sticky; top:0;" in site.INDEX
    assert "frame.contentWindow.print()" in page
    assert "getBoundingClientRect().height" in page
    assert "body.has-assistant" not in site.INDEX
    assert ':root[data-theme="light"]' in page and ':root[data-theme="dark"]' in page