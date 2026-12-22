import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carryover import backtest, maps, scout, utility
from carryover.utility import Spot


def _spot(agent="cypher", ability="trapwire", x=0, rounds=34, of_rounds=38, players=None):
    return Spot(
        agent=agent,
        ability=ability,
        x=x,
        y=0,
        rounds=rounds,
        of_rounds=of_rounds,
        callout="Test",
        players=players or [],
        bands={"0-20 s": 1.0},
        series=1,
        points=np.zeros((1, 2)),
    )


def test_counter_ideas_exist_for_every_side_and_family():
    assert set(scout.COUNTER) == {
        (side, family) for side in utility.SIDES for family in utility.FAMILIES
    }


def test_counter_text_reflects_side_and_round_count():
    spot = _spot()

    defender_text = scout._counter(spot, "defender")
    attacker_text = scout._counter(spot, "attacker")

    assert defender_text[0].isupper()
    assert defender_text.endswith("(34 of 38 rounds with Cypher).")
    assert ".." not in defender_text
    assert attacker_text != defender_text


def test_filter_attributes_include_values_family_and_escaped_players():
    spot = _spot(players=["A&B", 'Player "Q"'])
    item = scout.Item(n=7, spot=spot, layer="own")

    attrs = scout._attrs(item)

    assert 'data-n="7"' in attrs
    assert 'data-agent="cypher"' in attrs
    assert 'data-ability="trapwire"' in attrs
    assert 'data-layer="own"' in attrs
    assert f'data-fam="{utility.FAMILIES.index(spot.family)}"' in attrs
    assert 'data-players="A&amp;B|Player &quot;Q&quot;"' in attrs


def test_league_filter_attributes_hide_spot_players():
    item = scout.Item(n=2, spot=_spot(players=["Player One"]), layer="league")

    assert 'data-players=""' in scout._attrs(item)


def test_callout_labels_skip_off_floor_and_sites_and_keep_edge_labels_inside(monkeypatch):
    distance = np.zeros((maps.GRID, maps.GRID))
    distance[35:45, 35:45] = scout.OFF_FLOOR + 1
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: distance)
    monkeypatch.setattr(
        maps,
        "callouts",
        lambda map_name: [
            {"name": "Main", "region": "Main", "x": 30, "y": 30},
            {"name": "Off floor", "region": "Main", "x": 40, "y": 40},
            {"name": "Site", "region": "Site", "x": 20, "y": 20},
            {"name": "Edge", "region": "Main", "x": 10, "y": 25},
        ],
    )
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))

    labels = scout._callout_labels("synthetic", (10, 10, 40, 40))

    assert '<text class="co"' in labels
    assert ">MAIN</text>" in labels
    assert ">OFF FLOOR</text>" not in labels
    assert ">SITE</text>" not in labels
    edge = re.search(r'<text class="co" x="([\d.]+)" y="[\d.]+">EDGE</text>', labels)
    assert edge is not None
    assert 10 <= float(edge.group(1)) <= 50
    assert float(edge.group(1)) > 10


def _operator_data():
    rounds = [
        {
            "series_id": "s1",
            "game_id": "g1",
            "round": round_number,
            "player_id": "holder",
            "agent": "jett",
            "primary": "operator" if round_number <= utility.OP_MIN_HOLDS else "vandal",
            "side": "defender",
        }
        for round_number in range(1, 7)
    ] + [
        {
            "series_id": "s1",
            "game_id": "g1",
            "round": 7,
            "player_id": "one-round",
            "agent": "chamber",
            "primary": "operator",
            "side": "defender",
        }
    ]
    kill_rows = [
        (1, 1000, 10),
        (2, 1100, 25),
        (2, 1200, 45),
        (3, 5000, 10),
        (3, 5100, 25),
        (3, 5200, 45),
        (4, 10000, 10),
        (5, 11000, 25),
        (6, 12000, 45),
    ]
    kills = pd.DataFrame(
        [
            {
                "series_id": "s1",
                "game_id": "g1",
                "round": round_number,
                "player_id": "holder",
                "side": "defender",
                "x": x,
                "y": 0,
                "t": t,
            }
            for round_number, x, t in kill_rows
        ]
    )
    return pd.DataFrame(rounds), kills


def test_operator_profile_applies_hold_and_spot_thresholds(monkeypatch):
    pr, kills = _operator_data()
    monkeypatch.setattr(utility, "operator_kills", lambda map_name: kills)
    monkeypatch.setattr(utility, "player_names", lambda: {"holder": "Operator Holder", "one-round": "One Round"})
    monkeypatch.setattr(maps, "callout", lambda *args, **kwargs: "Test")

    profile = utility.operator_profile(pr, "synthetic", "defender")

    assert [holder["name"] for holder in profile.holders] == ["Operator Holder"]
    assert profile.holders[0]["op_rounds"] == utility.OP_MIN_HOLDS
    assert len(profile.spots) == 1
    spot = profile.spots[0]
    assert spot.kills == utility.OP_MIN_KILLS
    assert spot.rounds == 2
    assert sum(spot.bands.values()) == pytest.approx(1.0)


def test_operator_profile_uses_league_operator_share(monkeypatch):
    pr, kills = _operator_data()
    league_pr = pd.DataFrame(
        {"primary": ["operator", "vandal", "operator", "vandal"]}
    )
    monkeypatch.setattr(utility, "operator_kills", lambda map_name: kills)
    monkeypatch.setattr(utility, "player_names", lambda: {})
    monkeypatch.setattr(maps, "callout", lambda *args, **kwargs: "Test")

    profile = utility.operator_profile(pr, "synthetic", "defender", league_pr)

    assert profile.league_share == pytest.approx(0.5)


def test_side_names_and_backtest_paths():
    assert utility.SIDES == {"defender": "defense", "attacker": "attack"}
    assert backtest.bt_path("defender").name == "report_backtest.parquet"
    assert backtest.bt_path("attacker").name == "report_backtest_attack.parquet"


def test_scout_main_maps_attack_side_and_writes_side_specific_reports(tmp_path, monkeypatch):
    received_sides = []

    def fake_team_report(*args, **kwargs):
        received_sides.append(kwargs["side"])
        return object()

    monkeypatch.setattr(scout, "team_report", fake_team_report)
    monkeypatch.setattr(scout, "render", lambda report: "<html></html>")
    monkeypatch.setattr(scout, "REPORTS", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scout", "--team", "Cloud9 GC", "--map", "haven", "--side", "attack"],
    )

    scout.main()

    attack_report = tmp_path / "cloud9_gc_haven_attack.html"
    assert received_sides == ["attacker"]
    assert attack_report.read_text(encoding="utf-8") == "<html></html>"

    monkeypatch.setattr(sys, "argv", ["scout", "--team", "Cloud9 GC", "--map", "haven"])
    scout.main()

    defender_report = tmp_path / "cloud9_gc_haven.html"
    assert received_sides == ["attacker", "defender"]
    assert defender_report.read_text(encoding="utf-8") == "<html></html>"


def _site_checker():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_guard_reports_empty_folders_and_disallowed_file_types(tmp_path):
    check_site = _site_checker()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert any("empty or missing" in problem for problem in check_site.problems(empty))

    (tmp_path / ".env").write_text("TOKEN=not-a-secret\n", encoding="utf-8")
    assert any("file type not allowed" in problem for problem in check_site.problems(tmp_path))


def test_site_guard_reports_excess_shapes_and_unknown_tooltip_fields(tmp_path):
    check_site = _site_checker()
    report = tmp_path / "r"
    report.mkdir()
    (report / "x.html").write_text(
        '<main data-kind="team" data-side="defender"><section class="formations"></section>'
        '<section class="firstduels"></section><section class="pistols"></section></main>'
        '<g class="spot fam0">' + "<circle " * 5,
        encoding="utf-8",
    )

    problems = check_site.problems(tmp_path)

    assert any("5 circles for 1 set-ups" in problem for problem in problems)

    (report / "x.html").write_text(
        '<main data-kind="team" data-side="defender"><section class="formations"></section>'
        '<section class="firstduels"></section><section class="pistols"></section></main>'
        '<script type="application/json" id="tipdata">'
        + json.dumps({"1": {"t": "title", "x": "not allowed"}})
        + "</script>",
        encoding="utf-8",
    )
    problems = check_site.problems(tmp_path)

    assert any("tooltip 1 has fields ['x']" in problem for problem in problems)


def test_site_guard_accepts_a_small_aggregate_report(tmp_path):
    check_site = _site_checker()
    report = tmp_path / "r"
    report.mkdir()
    tipdata = {"1": {"t": "title", "l": "location", "s": "share", "w": "when", "p": "players"}}
    (report / "x.html").write_text(
        '<main data-kind="team" data-side="defender"><div class="figs">Defense rounds won</div>'
        '<section class="gameplan" id="gameplan"><h2>Game plan</h2><ol>'
        '<li data-tag="G1">[G1] Formation. <a href="#formations">see Formations</a></li>'
        '<li data-tag="G2">[G2] Retake. <a href="#retakes">see Retakes by site</a></li>'
        '<li data-tag="G3">[G3] Set-up. <a href="#setups">see Set-ups by agent</a></li>'
        '</ol></section><section id="setups"><p class="plain setup-note">Note.</p></section>'
        '<section class="formations"><h2 id="formations">Where the five stand at 0:10</h2>'
        '<p class="rotation-note" data-tag="F6">between 0:10 and 0:30</p></section>'
        '<section class="retakes"><h2 id="retakes">Retakes by site</h2><p data-tag="R0">No plant: won 1 of 1</p></section>'
        '<section class="plant-position-map"><p class="ppalt">No repeated callouts.</p></section>'
        '<section class="ultimates"></section>'
        '<section class="firstduels"></section><section class="pistols"></section></main>'
        '<g class="spot fam0"><circle /><circle /></g>'
        '<script type="application/json" id="tipdata">'
        + json.dumps(tipdata)
        + "</script>",
        encoding="utf-8",
    )

    assert check_site.problems(tmp_path) == []


def test_site_guard_requires_tactical_sections_and_counted_percentages(tmp_path):
    check_site = _site_checker()
    report = tmp_path / "r"
    report.mkdir()
    path = report / "attack.html"
    path.write_text(
        '<main data-kind="team" data-side="defender"><section class="formations">'
        '<div class="formation-row">A2 B2 40% · won 2 of 5</div></section></main>',
        encoding="utf-8",
    )

    problems = check_site.problems(tmp_path)

    assert any("formation percentages or wins lack round counts" in problem for problem in problems)

    path.write_text('<main data-kind="team" data-side="attacker"><section class="formations"></section>'
                    '<section class="firstduels"></section><section class="pistols"></section></main>',
                    encoding="utf-8")

    problems = check_site.problems(tmp_path)

    assert any("unexpected formation section on an attack report" in problem for problem in problems)
    assert any("attack site-hit section is missing" in problem for problem in problems)

    path.write_text(
        '<main data-kind="team" data-side="attacker">'
        '<div class="figs">Attack rounds won</div>'
        '<section class="gameplan" id="gameplan"><h2>Game plan</h2><ol>'
        '<li data-tag="G1">[G1] Site. <a href="#sitehits">see Where they hit</a></li>'
        '<li data-tag="G2">[G2] Execute. <a href="#executes">see Executes</a></li>'
        '<li data-tag="G3">[G3] Set-up. <a href="#setups">see Set-ups</a></li>'
        '</ol></section><section id="setups"><p class="plain setup-note">Note.</p></section>'
        '<section class="executes"><h2 id="executes">How they hit each site</h2></section>'
        '<section class="sitecalls"><h2 id="sitecalls">What follows: signals and the site</h2>'
        '<div class="call-list"><div class="call-row" data-tag="C1"><b>[C1]</b><span>4+ attackers at A at 0:20: A plant '
        'in 2 of 2 rounds (100%); league 60% (6 of 10); all their rounds 40% (2 of 5). Expect about 64% in a new match.'
        '</span></div></div></section>'
        '<section class="ultimates"></section>'
        '<section class="firstduels"></section><section class="pistols"></section>'
        '<section class="sitehits"><h2 id="sitehits">Where they hit</h2><div class="sitehit-row" data-sitebuy="{}"><b>[H1] A</b>'
        '<span>2 of 5 attack rounds with a plant here (40%)</span>'
        '<span>Median 1:15 after buy phase · won 1 of 2 (50%)</span></div></section>'
        '<section class="plant-position-map"><p class="ppalt">No repeated callouts.</p></section></main>',
        encoding="utf-8",
    )

    assert check_site.problems(tmp_path) == []