import html
import json
import re
from pathlib import Path
import importlib.util

import numpy as np

from carryover import scout, utility


def _spot(agent="viper", ability="toxic-screen", rounds=8, total=10):
    return utility.Spot(
        agent=agent, ability=ability, x=100, y=200, rounds=rounds, of_rounds=total,
        callout="C Site", near="C Site", players=["Player A"], bands={"0-20 s": 1.0},
        series=3, points=np.zeros((1, 2)),
    )


def _item(layer="own", spot=None):
    return scout.Item(n=1, spot=spot or _spot(), layer=layer, league_rate=0.1,
                      rate_count=1, rate_total=10, reason="Their own: league here 10%")


def _duels():
    return {"players": [{
        "name": "Player A", "duels": 8, "won_duels": 5, "t_med": 22,
        "kill_calls": ["C Main"], "death_calls": ["A Main"], "kill_round_wins": 4,
        "kill_rounds": 5, "death_round_wins": 1, "death_rounds": 3,
        "kill_bands": {"0-20 s": (3, 5)}, "death_bands": {"0-20 s": (2, 3)},
    }], "left_out": 1, "league": {}}


def _operator(share=0.6, median=0.4, rounds=20):
    return utility.OpProfile(
        holders=[{"name": "Player A", "agents": ["viper"], "op_rounds": round(share * rounds),
                  "rounds": rounds, "kills": 2, "opening": 1, "t_med": 40, "bands": {}}],
        spots=[], league_share=median, rounds=rounds, team_shares=[median - 0.1, median, median + 0.1],
    )


def _attack_report(**changes):
    after = {"zone": "C", "plants": 6, "measured": 5, "missing": 1, "mean_alive": 3.2,
             "callouts": [{"name": "C Bend", "rounds": 4}, {"name": "C Main", "rounds": 3}]}
    site = {"zone": "C", "plants": 6, "share": 0.6, "t_med": 43, "won": 4, "by_buy": {}, "after": after}
    post_site = {"zone": "C", "plants": 6, "total_rounds": 10, "won": 4, "defuses": 0,
                 "t_med": 43, "alive_threshold": 4, "alive_high": {"rounds": 3, "won": 2},
                 "alive_low": {"rounds": 3, "won": 2}, "league": {"won": 7, "total": 20, "share": 0.35},
                 "after": after}
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
        items=[], agents=[], kpis=[], lead="Team X planted C in 6 of 10 attack rounds on Lotus (60%).",
        lead_note="Their strongest set-up is Toxic Screen at C Site.", side="attacker",
        site_hits={"total": 10, "sites": [site, {"zone": "A", "plants": 2, "share": 0.2, "t_med": 60,
                                                  "won": 1, "by_buy": {}}],
                   "without": {"rounds": 2, "won": 1, "share": 0.2, "by_buy": {}}},
        executes={"sites": [{"zone": "C", "plants": 6,
                              "opening_call": {"agent": "fade", "ability": "prowler", "count": 3},
                              "pairs": [
                                  {"agent": "fade", "ability": "prowler", "callout": "C Lobby", "count": 4,
                                   "median_before": 18, "league": {"share": 0.5, "count": 10, "total": 20}},
                                  {"agent": "omen", "ability": "paranoia", "callout": "C Main", "count": 3,
                                   "median_before": 14, "league": {"share": 0.4, "count": 8, "total": 20}},
                              ]}], "too_few": []},
        post_plant={"sites": [post_site], "no_plant": {"rounds": 2, "won": 1}},
        duels=_duels(),
        pistol={"rounds": 7, "won": 5, "plants": {"C": 3}, "formations": {}, "most_sites": {},
                "after_won": {"rounds": 4, "buys": {"full": (2, 1)}},
                "after_lost": {"rounds": 3, "buys": {"force": (2, 1)}}},
        ultimates={"rows": [], "missing": []}, op=_operator(),
        site_calls=_site_calls(),
    )
    for key, value in changes.items():
        setattr(report, key, value)
    return report


def _site_calls():
    position = {"signal": "position|4|C|20", "kind": "position", "zone": "C", "count": 4, "t": 20, "agent": "",
                "ability": "", "rounds": 8, "plants": {"C": 6, "no plant": 2}, "k": 6, "share": 0.75,
                "base_k": 6, "base_share": 0.6, "league": {"k": 6, "n": 10, "share": 0.6, "same_signal": True},
                "expected": 18 / 28}
    cast = {"signal": "utility|fade|prowler|C", "kind": "utility", "zone": "C", "count": 0, "t": 0, "agent": "fade",
            "ability": "prowler", "rounds": 8, "plants": {"C": 6, "A": 1, "no plant": 1}, "k": 6, "share": 0.75,
            "base_k": 6, "base_share": 0.6, "league": {"k": 5, "n": 10, "share": 0.5, "same_signal": True},
            "expected": 16 / 28}
    return {"total": 10, "base": {"C": 6, "A": 2, "no plant": 2}, "calls": [position, cast],
            "no_call": [{"zone": "A", "plants": 2}], "against": None,
            "shapes": {"total": 10, "top": [{"formation": "A1 C4", "rounds": 4, "share": 0.4, "won": 3,
                                             "plants": {"C": 3, "no plant": 1}}]}}


def _defense_report(**changes):
    own = _item()
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus defense", map_name="lotus",
        items=[own], agents=[], kpis=[], lead="Their own: expect Viper's Toxic Screen at C Site.",
        lead_note="Their strongest own set-up: Viper's Toxic Screen at C Site, 8 of 10 rounds.",
        side="defender", formation={
            "total": 100,
            "top": [{"formation": "A2 B2 Mid1", "rounds": 20, "share": 0.2, "won": 10}],
            "stacked": {"rounds": 44, "won": 20, "total": 100},
            "rotations": {"rounds": 40, "total": 100, "moves": [{"from": "B", "to": "C", "count": 18}]},
        },
        post_plant={"sites": [
            {"zone": "A", "plants": 20, "total_rounds": 100, "won": 16, "t_med": 45, "defuses": 10,
             "alive_threshold": 3, "alive_high": {"rounds": 12, "won": 10},
             "alive_low": {"rounds": 8, "won": 6}, "league": {"won": 4, "total": 20, "share": 0.2}},
            {"zone": "B", "plants": 10, "total_rounds": 100, "won": 1, "t_med": 55, "defuses": 1,
             "alive_threshold": 3, "alive_high": {"rounds": 5, "won": 1},
             "alive_low": {"rounds": 5, "won": 0}, "league": {"won": 5, "total": 10, "share": 0.5}},
            {"zone": "C", "plants": 10, "total_rounds": 100, "won": 7, "t_med": 50, "defuses": 3,
             "alive_threshold": 3, "alive_high": {"rounds": 5, "won": 4},
             "alive_low": {"rounds": 5, "won": 3}, "league": {"won": 6, "total": 10, "share": 0.6}},
        ], "no_plant": {"rounds": 60, "won": 30}},
        duels=_duels(),
        ultimates={"rows": [{"player": "Player A", "agent": "viper", "ability": "viper's pit",
                              "rounds": 6, "of_rounds": 100, "share": 0.06, "t_med": 58,
                              "zones": {"C": 4, "A": 2}, "after_plant": 2}], "missing": []},
    )
    for key, value in changes.items():
        setattr(report, key, value)
    return report


def _visible_section(page, class_name):
    match = re.search(fr'<section class="{re.escape(class_name)}"[^>]*>(.*?)</section>', page, re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", match.group(1))) if match else ""


def test_attack_plan_follows_rules_and_skips_empty_execute_and_afterplant():
    report = _attack_report()
    plan = scout.game_plan(report)

    assert [line["tag"] for line in plan] == ["G1", "G2", "G3", "G4", "G5", "G6"]
    assert [line["anchor"] for line in plan] == ["sitehits", "sitecalls", "sitehits", "firstduels", "pistols", "operator"]
    assert plan[0]["text"] == ("They won 4 of 6 rounds with a plant at C, 1 of 2 at A; 1 of 2 without a plant.")
    assert plan[0]["text"] != report.lead  # the headline above the block already gives the site split
    assert plan[1]["text"].startswith("Site calls: 4+ attackers at C at 0:20: C plant in 6 of 8 rounds (75%), "
                                      "expect about 64%; Fade's Prowler from C in the first 25 s: C plant in 6 of 8")
    assert plan[1]["text"].index("4+ attackers") < plan[1]["text"].index("Prowler from C in") \
        < plan[1]["text"].index("On C hits:")
    assert "came first" not in plan[1]["text"] and "Call the" not in plan[1]["text"]
    assert "Fade Prowler from C Lobby in 4 of 6, 0:18 before the plant" in plan[1]["text"]
    assert "Omen Paranoia from C Main in 3 of 6, 0:14 before the plant" in plan[1]["text"]
    assert plan[1]["also"] == [("executes", "How they hit each site")]
    assert "3.2 attackers alive" in plan[2]["text"] and "C Bend in 4" in plan[2]["text"]
    assert "Player A" in plan[3]["text"] and "won 5 of 8, median 0:22" in plan[3]["text"]
    assert plan[4]["text"] == "They won 5 of 7 pistol rounds on this side; planted most often at C (3 of 7)."
    assert plan[5]["text"] == "Player A holds the Operator in 12 of 20 rounds (60%); other teams' main Operator player: median 40%."

    sparse = _attack_report(executes=None, post_plant=None, site_hits={"total": 10, "sites": [],
                                                                       "without": {"rounds": 0, "won": 0}})
    sparse_plan = scout.game_plan(sparse)
    assert [line["tag"] for line in sparse_plan] == ["G1", "G2", "G3"]
    assert [line["anchor"] for line in sparse_plan] == ["firstduels", "pistols", "operator"]


def test_operator_line_requires_share_strictly_above_median():
    report = _attack_report(op=_operator(share=0.4, median=0.4))

    assert [line["anchor"] for line in scout.game_plan(report)] == [
        "sitehits", "sitecalls", "sitehits", "firstduels", "pistols",
    ]


def test_attack_plan_without_calls_keeps_the_execute_pairs():
    plan = scout.game_plan(_attack_report(site_calls={"total": 10, "calls": [], "no_call": [], "against": None}))

    assert plan[1]["anchor"] == "executes"
    assert plan[1]["text"].startswith("On C hits: Fade Prowler from C Lobby in 4 of 6")


def test_defense_retakes_choose_largest_absolute_gap_and_keep_rule_order():
    plan = scout.game_plan(_defense_report())

    assert [line["anchor"] for line in plan] == ["formations", "formations", "retakes", "setups", "firstduels", "ultimates"]
    assert plan[2]["text"] == "Their A retake: won 16 of 20, above the league's 20% (4 of 20)."
    assert "A2 B2 Mid1 in 20 of 100" in plan[0]["text"]
    assert "changed site between 0:10 and 0:30 in 40 of 100 rounds" in plan[1]["text"]
    assert "Viper's Toxic Screen" in plan[3]["text"]
    assert "Viper's Pit" in plan[5]["text"] and "median 0:58" in plan[5]["text"]


def test_defense_retake_plan_can_name_the_largest_gap_below_league():
    report = _defense_report()
    report.post_plant["sites"][0]["won"] = 2
    report.post_plant["sites"][0]["league"] = {"won": 16, "total": 20, "share": 0.8}
    report.post_plant["sites"][1]["league"] = {"won": 5, "total": 10, "share": 0.5}

    assert "A retake: won 2 of 20, below the league's 80%" in scout.game_plan(report)[2]["text"]


def test_defense_own_setup_matches_the_headline_note_when_headline_is_standard():
    standard = _item("standard", _spot(rounds=9, total=10))
    own = _item("own", _spot(ability="shear", rounds=2, total=10))
    own.spot.series = 2
    report = _defense_report(items=[standard, own])
    lead, note = scout._lead("Team X", "lotus", [standard, own], "defender")

    assert "Expect Viper's Toxic Screen" in lead
    assert "Their strongest own set-up: Shear" in note
    assert "Their own set-up: Viper's Shear" in scout.game_plan(report)[3]["text"]


def test_self_scout_speaks_of_us_and_says_once_that_opponents_see_it():
    for report in (_defense_report(self_scout=True, kicker="Self-scouting"),
                   _attack_report(self_scout=True, kicker="Self-scouting")):
        plan = scout.game_plan(report)
        assert len(plan) == 6
        assert not any(re.search(r"\b(they|their)\b", line["text"], re.I) for line in plan), [line["text"] for line in plan]
        assert any(re.search(r"\b(we|our)\b", line["text"], re.I) for line in plan)
        assert sum("what opponents can see of us" in line for line in scout.facts(report)["lines"]) == 1


def test_pistol_line_never_names_rounds_without_a_plant_as_the_zone():
    report = _attack_report()
    report.pistol["plants"] = {"no plant": 4, "A": 2, "C": 1}
    assert "planted most often at A (2 of 7)" in scout.game_plan(report)[4]["text"]
    report.pistol["plants"] = {"no plant": 7}
    assert scout.game_plan(report)[4]["text"] == "They won 5 of 7 pistol rounds on this side."


def test_retake_line_does_not_rest_on_a_few_plants():
    def site(zone, plants, won):
        return {"zone": zone, "plants": plants, "won": won, "league": {"won": 30, "total": 100, "share": 0.3}}
    assert scout._plan_retake([site("A", 20, 8), site("B", 2, 2)])["zone"] == "A"
    assert scout._plan_retake([site("A", 3, 1), site("B", 5, 2)])["zone"] == "B"  # none has enough: the most planted
    assert scout._plan_retake([]) is None


def test_operator_line_needs_enough_rounds_with_it():
    report = _attack_report(op=_operator(share=0.04, median=0.02, rounds=76))  # 3 of 76 rounds
    assert "operator" not in [line["anchor"] for line in scout.game_plan(report)]


def test_thin_own_setup_is_flagged():
    item = _item()
    item.spot.series = 2
    assert "2 series, thin evidence" in scout.game_plan(_defense_report(items=[item]))[3]["text"]
    assert "thin" not in scout.game_plan(_defense_report())[3]["text"]


def test_a_roster_with_nothing_to_say_has_no_block(monkeypatch):
    report = _attack_report(kicker="New roster scouting", items=[], op=None, site_hits=None, executes=None,
                            post_plant=None, duels=None, pistol=None)
    assert scout.game_plan(report) == []
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda *args: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda *args: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    assert 'id="gameplan"' not in scout.render(report)
    assert not any("Game plan" in line for line in scout.facts(report)["lines"])


def test_roster_title_and_attack_uses_history_rules_only(monkeypatch):
    report = _attack_report(kicker="New roster scouting", site_hits=None, executes=None, post_plant=None,
                            duels=None, pistol=None, items=[_item()], self_scout=False,
                            ultimates={"rows": [{"player": "Player A", "agent": "viper", "ability": "viper's pit",
                                                  "rounds": 6, "of_rounds": 10, "share": 0.6, "t_med": 58,
                                                  "zones": {"C": 4}, "after_plant": 2}], "missing": []})
    plan = scout.game_plan(report)
    assert [line["anchor"] for line in plan] == ["setups", "ultimates", "operator"]

    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda *args: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda *args: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda _map, x, y: (x, y))
    page = scout.render(report)
    assert '<h2>Game plan, from their history</h2>' in page
    assert all(f'href="#{line["anchor"]}"' in page for line in plan)


def test_render_and_facts_keep_order_links_and_move_headline_note(monkeypatch):
    report = _defense_report()
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda *args: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda *args: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda _map, x, y: (x, y))

    page = scout.render(report)
    facts = scout.facts(report)["lines"]
    plan_rows = re.findall(r'<li data-tag="(G\d+)">(.*?)</li>', page, re.S)
    assert [tag for tag, _ in plan_rows] == [f"G{i}" for i in range(1, 7)]
    for line, (tag, row) in zip(scout.game_plan(report), plan_rows):
        assert html.escape(line["text"]) in row
        assert f'href="#{line["anchor"]}"' in row
        assert f'id="{line["anchor"]}"' in page
    g_positions = [next(i for i, line in enumerate(facts) if line.startswith(f"[{tag}]") )
                   for tag, _ in plan_rows]
    assert g_positions == sorted(g_positions)
    assert max(g_positions) < next(i for i, line in enumerate(facts) if line.startswith("[1]"))
    assert 'class="finding"><p class="lead">' in page
    assert '<p class="plain setup-note">Their strongest own set-up: Viper&#x27;s Toxic Screen at C Site, 8 of 10 rounds.</p>' in page
    assert '<p class="note">' not in page


def test_gameplan_figures_are_all_reused_in_their_linked_section(monkeypatch):
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda *args: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda *args: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda _map, x, y: (x, y))
    classes = {"sitehits": "sitehits", "executes": "executes", "firstduels": "firstduels",
               "pistols": "pistols", "operator": "operator", "formations": "formations",
               "retakes": "retakes", "setups": "list", "ultimates": "ultimates", "sitecalls": "sitecalls"}

    for report in (_attack_report(), _defense_report()):
        page = scout.render(report)
        for line in scout.game_plan(report):
            anchors = [line["anchor"], *(anchor for anchor, _ in line.get("also", []))]
            assert all(f'href="#{anchor}"' in page for anchor in anchors)
            body = " ".join(_visible_section(page, classes[anchor]) for anchor in anchors)
            assert body, line["anchor"]
            counts = re.findall(r"\b\d+\s+of\s+\d+\b|\b\d+/\d+\b", line["text"])
            figures = counts + re.findall(r"\b\d+:\d{2}\b|\b\d+%\b|\b\d+\.\d+\b", line["text"])
            assert all(figure in body for figure in figures), (line["tag"], figures, body)


def test_gameplan_styles_wrap_on_small_screens_and_stay_together_in_print():
    assert ".gameplan li { padding-left:40px; text-indent:-40px; color:var(--ink-2); overflow-wrap:anywhere; }" in scout.CSS
    print_styles = scout.CSS.split("@media print", 1)[1]
    assert ".gameplan ~ .grid:has(> #setups) { break-before:page; }" in print_styles
    assert ".finding, .gameplan, .key { break-inside:avoid; }" in print_styles


def test_site_guard_checks_gameplan_lines_anchors_percentages_and_note(tmp_path):
    checker_path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_game_plan", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    folder = tmp_path / "r"
    folder.mkdir()
    (folder / "report.html").write_text(
        '<main data-kind="team" data-side="defender"><div class="figs">Defense rounds won</div>'
        '<section class="gameplan" id="gameplan"><h2>Game plan</h2><ol>'
        '<li data-tag="G1">[G1] A2 B2 in 20 of 100 rounds (20%). <a href="#formations">see Formations</a></li>'
        '<li data-tag="G2">[G2] B to C in 4 of 10. <a href="#retakes">see Retakes</a></li>'
        '<li data-tag="G3">[G3] Their own set-up. <a href="#setups">see Set-ups</a></li>'
        '</ol></section><div class="finding"><p class="lead">Headline.</p></div>'
        '<section id="setups"><p class="plain setup-note">Note.</p></section>'
        '<section class="formations"><h2 id="formations">Where the five stand at 0:10</h2>'
        '<p data-tag="F6">between 0:10 and 0:30</p></section>'
        '<section class="retakes"><h2 id="retakes">Retakes by site</h2><p data-tag="R0">No plant: won 1 of 1</p></section>'
        '<section class="plant-position-map"><p class="ppalt">No repeated callouts.</p></section>'
        '<section class="ultimates"></section><section class="firstduels"></section>'
        '<section class="pistols"></section></main>', encoding="utf-8")
    (folder / "report.json").write_text(json.dumps({"title": "Report", "lines": ["Headline: Headline. Note."]}), encoding="utf-8")

    assert checker.problems(tmp_path) == []

    (folder / "report.html").write_text(
        (folder / "report.html").read_text(encoding="utf-8").replace("href=\"#retakes\"", "href=\"#missing\"")
        .replace("20 of 100 rounds (20%)", "20%"), encoding="utf-8")
    problems = checker.problems(tmp_path)
    assert any("no working section anchor" in problem for problem in problems)
    assert any("percentage lacks counts" in problem for problem in problems)


def test_own_setup_seen_in_one_series_comes_after_one_that_came_back():
    once, back = _item("own", _spot(ability="shear", rounds=6, total=10)), _item("own", _spot(rounds=15, total=33))
    once.spot.series, back.spot.series = 1, 2
    assert scout._strongest_own([once, back]) is back
    assert scout._strongest_own([once]) is once
