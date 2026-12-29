import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import scout, utility


def _spot(*, agent="viper", ability="toxic-screen", x=1000, y=1000, rounds=10, of_rounds=100,
          callout="A Site", near=None, aim=0, line_aim=None, series=4):
    return utility.Spot(
        agent=agent, ability=ability, x=x, y=y, rounds=rounds, of_rounds=of_rounds,
        callout=callout, players=["Player"], bands={"Buy phase": 1.0}, series=series,
        points=np.array([[x, y]]), near=near or callout, aim=aim,
        aim_spread=0 if aim is not None else 90, toward="A Hut" if aim is not None else "",
        line_aim=line_aim if line_aim is not None else (0 if ability == "toxic-screen" else None),
    )


def test_setup_reasons_explain_distance_wall_match_and_use_league_names(monkeypatch):
    mine = _spot(agent="cypher", ability="shear", callout="C Site", x=1000)
    far = _spot(agent="cypher", ability="shear", callout="A Stairs", near="A Stairs", x=1500, rounds=18)
    monkeypatch.setattr(utility, "league_rate_counts", lambda *args: (13, 100))

    item = scout._items([mine], [far], pd.DataFrame(), pd.DataFrame())[0]
    row = scout._rows(scout.Report("Opponent scouting", "X", "Lotus", "lotus", [item], [], [], "", ""))

    assert item.layer == "standard"
    assert item.reference is far and item.distance_m == 5
    assert item.reason == ("Standard: 5 m from the league's usual Shear at A Stairs; "
                           "league uses it in 18% of rounds there (18 of 100 rounds)")
    assert "A Stairs" in row and "C Site" not in row
    assert item.spot.x == 1000

    wall = _spot(ability="toxic-screen", callout="A Site", x=1000, line_aim=0)
    league_wall = _spot(ability="toxic-screen", callout="B Main", near="B Main", x=1900,
                        line_aim=6, rounds=3, of_rounds=20)
    wall_item = scout._items([wall], [league_wall], pd.DataFrame(), pd.DataFrame())[0]

    assert wall_item.layer == "standard"
    assert "its line runs 1 m from the league's wall at B Main, aim 6 degrees apart" in wall_item.reason
    assert "league uses it in 15% of rounds there (3 of 20 rounds)" in wall_item.reason
    assert scout._display_spot(wall_item).callout == "B Main"
    assert scout._display_spot(wall_item).x == wall.x


def test_setup_reasons_cover_rate_only_and_own_with_or_without_a_reference(monkeypatch):
    monkeypatch.setattr(utility, "league_rate_counts", lambda spot, casts, rounds: (43, 100))
    mine = _spot(ability="shear", agent="cypher", x=5000)
    far = _spot(ability="shear", agent="cypher", x=0, callout="A Main")
    rate_standard = scout._items([mine], [far], pd.DataFrame(), pd.DataFrame())[0]
    assert rate_standard.layer == "standard"
    assert rate_standard.reference is None
    assert rate_standard.reason == "Standard: league here 43% (43 of 100 rounds)"

    monkeypatch.setattr(utility, "league_rate_counts", lambda *args: (11, 100))
    own_with_reference = scout._items([mine], [far], pd.DataFrame(), pd.DataFrame())[0]
    assert own_with_reference.layer == "own"
    assert own_with_reference.reference is far
    assert "the nearest league Shear listed is at A Main, 50 m away" in own_with_reference.reason
    assert "league here 11% (11 of 100 rounds)" in own_with_reference.reason

    own_without_reference = scout._items([mine], [], pd.DataFrame(), pd.DataFrame())[0]
    assert own_without_reference.layer == "own"
    assert "no league Shear listed on this map and side" in own_without_reference.reason


def test_reason_text_is_on_rows_and_in_assistant_facts(monkeypatch):
    monkeypatch.setattr(utility, "league_rate_counts", lambda *args: (5, 100))
    item = scout._items([_spot(ability="shear", agent="cypher")], [], pd.DataFrame(), pd.DataFrame())[0]
    report = scout.Report("Opponent scouting", "X", "Lotus", "lotus", [item], [], [], "", "")

    row = scout._rows(report)
    facts = next(line for line in scout.facts(report)["lines"] if line.startswith("[1]"))

    assert f'<div class="reason">{item.reason}</div>' in row
    assert item.reason in facts
    assert 'data-tag="1"' in row and 'data-n="1"' in row


def test_defense_headline_uses_inconsistent_throw_only_without_readable_established_own():
    noisy = _spot(agent="vyse", ability="razorvine", aim=None, rounds=30, of_rounds=40)
    readable = _spot(agent="cypher", ability="trapwire", rounds=15, of_rounds=40)
    items = [scout.Item(1, noisy, "own", league_rate=0.11, rate_count=11, rate_total=100),
             scout.Item(2, readable, "own")]

    lead, _ = scout._lead("Team X", "lotus", items)
    noisy_only, _ = scout._lead("Team X", "lotus", items[:1])

    assert "Cypher's Trapwire" in lead
    assert "thrown from A Site, a spot other teams rarely throw it from" in noisy_only
    assert "where it lands varies" in noisy_only


def _operator_league_frame():
    rows = []
    for team_id, total, op_rounds in (("t1", 20, 3), ("t2", 20, 1), ("t3", 21, 4), ("small", 19, 18)):
        for round_no in range(1, total + 1):
            rows.append({"series_id": f"{team_id}-s", "game_id": f"{team_id}-g", "round": round_no,
                         "team_id": team_id, "player_id": f"{team_id}-main", "primary":
                         "operator" if round_no <= op_rounds else "rifle"})
    return pd.DataFrame(rows)


def test_operator_reference_uses_team_medians_and_excludes_short_samples():
    shares = utility.op_team_shares(_operator_league_frame())
    profile = utility.OpProfile(holders=[{"name": "Player", "op_rounds": 15, "rounds": 100,
                                         "kills": 0, "bands": {}}],
                                spots=[], league_share=0.0, rounds=100, team_shares=shares)

    reference = scout._op_reference(profile, "defender")

    assert shares == [3 / 20, 1 / 20, 4 / 21]
    assert "median 15% of defense rounds here across 3 teams" in reference
    assert "2 of 3 teams have one at 15% or more" in reference
    assert "Other teams' main Operator player" in scout.op_lead(profile, "defender")


def test_zero_operator_threshold_does_not_count_teams_without_a_holder():
    profile = utility.OpProfile(holders=[], spots=[], league_share=0.0, rounds=0,
                                team_shares=[0.0, 0.08, 0.12])

    reference = scout._op_reference(profile, "attacker")

    assert "Other teams' main Operator player holds it in a median 8% of attack rounds here across 3 teams." == reference
    assert "at 0% or more" not in reference


def test_rotation_counts_site_to_site_only_and_reports_top_moves():
    records = []
    moves = (("A", "B"), ("B", "C"), ("C", "A"), ("A", "B"), ("A", "Mid"), ("other", "B"))
    for index, (start, end) in enumerate(moves):
        round_no = 1 if index < 3 else 2
        player = f"p{index}"
        base = {"series_id": "s", "game_id": "g", "round": round_no, "team_id": "t", "player_id": player}
        records.extend([{**base, "zone": start, "sample": "early"},
                        {**base, "zone": end, "sample": "late"}])
    samples = pd.DataFrame(records)
    early = samples[samples["sample"] == "early"].drop(columns="sample")
    late = samples[samples["sample"] == "late"].drop(columns="sample")
    rounds = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": n, "team_id": "t"}
                           for n in (1, 2, 3)])

    result = utility.rotations(early, late, rounds, "lotus")

    assert result["rounds"] == 2 and result["total"] == 3
    assert result["moves"][0] == {"from": "A", "to": "B", "count": 2}
    assert sum(move["count"] for move in result["moves"]) == 4


def test_pistol_defense_aggregate_reports_site_tie_in_text_and_facts():
    pistol = {"rounds": 7, "won": 3, "formations": {"A1 B2": 1, "A2 C1": 1},
              "most_sites": {"C": 3, "A": 2, "B": 1, "tied": 1},
              "after_won": {"rounds": 0, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}}
    report = scout.Report("Opponent scouting", "X", "Lotus", "lotus", [], [], [], "", "", pistol=pistol)
    expected = "No formation repeated; most defenders on C in 3 of 7 pistol rounds, on A in 2, on B in 1, tied in 1 of 7."

    assert expected in scout._pistol_section(report)
    assert expected in "\n".join(scout.facts(report)["lines"])


def test_pistol_defense_lists_repeated_formations_and_the_rest():
    pistol = {"rounds": 7, "won": 2, "formations": {"A1 B3 C1": 4, "A2 C3": 1, "A1 B2 C2": 1, "C5": 1},
              "most_sites": {}, "after_won": {"rounds": 0, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}}

    assert scout._pistol_formation_text(pistol) == "Pistol formations at 0:10: A1 B3 C1 in 4 of 7; the other 3 did not repeat."


def test_pistol_defense_orders_sites_by_count():
    pistol = {"rounds": 5, "formations": {}, "most_sites": {"A": 1, "B": 3, "tied": 1}}

    assert scout._pistol_formation_text(pistol) == ("No formation repeated; most defenders on B in 3 of 5 pistol rounds, "
                                                    "on A in 1, tied in 1 of 5.")


def test_roster_coverage_names_history_agents_and_missing_agents():
    names = {"p1": "gia", "p2": "sarie", "p3": "yunie", "p4": "marceline", "p5": "leelee"}
    pr = pd.DataFrame([
        {"player_id": "p1", "agent": "omen"}, {"player_id": "p2", "agent": "viper"},
        {"player_id": "p3", "agent": "viper"}, {"player_id": "p3", "agent": "vyse"},
        {"player_id": "p3", "agent": "cypher"}, {"player_id": "p4", "agent": "jett"},
    ])

    coverage = scout._roster_coverage(list(names), names, pr, "lotus", "defender",
                                     ["fade", "neon", "omen", "viper", "vyse"])

    assert coverage.startswith("History on Lotus defense with the agents set above for 3 of 5 players:")
    assert "gia (Omen), sarie (Viper), yunie (Viper, Vyse)" in coverage
    assert "None with those agents for marceline and leelee: for Fade and Neon, read the grey league set-ups." in coverage


def test_round_wins_kpi_shows_counts_for_subject_and_league(monkeypatch):
    results = iter(((33, 71), (48, 100)))
    monkeypatch.setattr(utility, "rounds_won", lambda *args: next(results))

    tile = scout._round_wins_kpi(pd.DataFrame(), pd.DataFrame(), "lotus", "defender")

    assert tile == ("33 of 71", "Defense rounds won", "46%; league defense here 48% (48 of 100)")


def test_round_wins_kpi_grid_uses_responsive_and_print_columns():
    css = scout.CSS
    desktop = css.split("@media (max-width: 1000px)", 1)[0]
    tablet_mobile = css.split("@media (max-width: 1000px)", 1)[1].split("@media (max-width: 640px)", 1)[0]
    printed = css.split("@media print", 1)[1]

    assert ".figs { display:grid; grid-template-columns:repeat(5,minmax(0,1fr))" in desktop
    assert ".figs { grid-template-columns:repeat(2,minmax(0,1fr))" in tablet_mobile
    assert ".figs { grid-template-columns:repeat(5,minmax(0,1fr))" in printed


def _check_site():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_coach_review_two", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_guard_checks_reasons_facts_tags_and_counter_wording(tmp_path):
    report = tmp_path / "r"
    report.mkdir()
    html_path = report / "lotus.html"
    html_path.write_text(
        '<main data-kind="team" data-side="defender"><div class="figs">Defense rounds won</div>'
        '<section class="gameplan" id="gameplan"><h2>Game plan</h2><ol>'
        '<li data-tag="G1">[G1] Formation. <a href="#formations">see Formations</a></li>'
        '<li data-tag="G2">[G2] Retake. <a href="#retakes">see Retakes by site</a></li>'
        '<li data-tag="G3">[G3] Set-up. <a href="#setups">see Set-ups by agent</a></li>'
        '</ol></section><section id="setups"><p class="plain setup-note">Note.</p></section>'
        '<section class="formations"><h2 id="formations">Where the five stand at 0:10</h2>'
        '<p data-tag="F6">between 0:10 and 0:30</p></section>'
        '<section class="retakes"><h2 id="retakes">Retakes by site</h2><p data-tag="R0">No plant: won 1 of 1</p></section>'
        '<section class="plant-position-map"><p class="ppalt">No repeated callouts.</p></section>'
        '<section class="ultimates"></section><section class="firstduels"></section>'
        '<section class="pistols"></section><div class="row fam0 layer-own" data-tag="1" data-n="1">'
        '<div class="reason">Their own: no league setup listed</div><div class="counter">Clear it with utility.</div></div>'
        '<div data-tag="L1"></div><div data-tag="H1"></div><div data-tag="D1"></div>'
        '<div data-tag="P1"></div><div data-tag="P2"></div><div data-tag="O1"></div>'
        '<h2 data-tag="Op">Operator</h2></main>', encoding="utf-8")
    facts_path = report / "lotus.json"
    facts_path.write_text(json.dumps({"title": "Lotus", "lines": [
        "[G1] Formation", "[G2] Retake", "[G3] Setup",
        "[1] setup", "[L1] lineup", "[H1] plant", "[D1] duel", "[P1] pistol", "[P2] follow-up",
        "[O1] angle", "[Op] holder", "[F6] rotation",
    ]}), encoding="utf-8")

    assert _check_site().problems(tmp_path) == []

    html_path.write_text(html_path.read_text(encoding="utf-8").replace('data-tag="L1"', 'data-tag="L2"')
                         .replace("Clear it with utility.", "They won 2 of 3 rounds; clear it with utility."),
                         encoding="utf-8")
    problems = _check_site().problems(tmp_path)
    assert any("facts tag [L1] has no matching report row" in problem for problem in problems)
    assert any("counter idea contains a round-win statement" in problem for problem in problems)