import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import scout, utility


def _spot(*, ability="toxic-screen", agent="viper", x=1000, y=1000, aim=0, line_aim=0,
          callout="A Site", rounds=10, of_rounds=20):
    return utility.Spot(
        agent=agent, ability=ability, x=x, y=y, rounds=rounds, of_rounds=of_rounds,
        callout=callout, near=callout, players=["Player"], bands={"Buy phase": 1.0}, series=3,
        points=np.array([[x, y]]), aim=aim, aim_spread=0 if aim is not None else 90,
        line_aim=line_aim if ability == "toxic-screen" else None,
    )


def _retake_report(*, kicker="Opponent scouting", post_plant=None, side="defender"):
    site = {
        "zone": "C", "plants": 21, "retake_plants": 19, "left_out": 2, "total_rounds": 71,
        "won": 9, "defuses": 8, "t_med": 48, "alive_threshold": 3,
        "alive_high": {"rounds": 10, "won": 7}, "alive_low": {"rounds": 9, "won": 2},
        "league": {"won": 7, "total": 22, "share": 7 / 22},
    }
    return scout.Report(
        kicker=kicker, title="Team X", subtitle="Lotus defense", map_name="lotus", items=[], agents=[],
        kpis=[], lead="", lead_note="", side=side,
        post_plant=post_plant or {"sites": [site], "no_plant": {"rounds": 16, "won": 13}},
    )


def _check_site():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_coach_review_three", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_operator_reference_and_holder_show_full_buy_counts_and_hide_sub_five_threshold():
    sparse = utility.OpProfile(
        holders=[{"name": "Player", "op_rounds": 3, "rounds": 100, "kills": 0, "bands": {}}],
        spots=[], league_share=0.0, rounds=100, team_shares=[0.0, 0.03],
    )
    reference = scout._op_reference(sparse, "defender")
    assert "median 2% of defense rounds here across 2 teams." in reference
    assert "at 0% or more" not in reference

    holder = {"name": "marceline", "agents": ["jett"], "op_rounds": 11, "rounds": 71,
              "full_op_rounds": 9, "full_rounds": 46, "kills": 0, "bands": {}}
    profile = utility.OpProfile(holders=[holder], spots=[], league_share=0, rounds=71,
                                team_shares=[0.09, 0.12])
    expected = "11 of 71 rounds (15%), 9 of 46 full buys (20%)"
    assert expected in scout.op_lead(profile, "defender")

    report = scout.Report("Opponent scouting", "X", "Lotus defense", "lotus", [], [], [], "", "",
                          side="attacker", op=profile)
    section = scout._operator(report, "", (0, 0, 100, 100))
    facts = "\n".join(scout.facts(report)["lines"])
    plan = "\n".join(line["text"] for line in scout.game_plan(report))
    assert expected in section and expected in facts and expected in plan


def test_operator_profile_counts_operator_holds_within_full_buys(monkeypatch):
    pr = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "player_id": "p", "team_id": "t",
         "side": "defender", "agent": "jett", "primary": "operator", "buy": "full"},
        {"series_id": "s", "game_id": "g", "round": 2, "player_id": "p", "team_id": "t",
         "side": "defender", "agent": "jett", "primary": "operator", "buy": "force"},
        {"series_id": "s", "game_id": "g", "round": 3, "player_id": "p", "team_id": "t",
         "side": "defender", "agent": "jett", "primary": "rifle", "buy": "full"},
        {"series_id": "s", "game_id": "g", "round": 4, "player_id": "p", "team_id": "t",
         "side": "defender", "agent": "jett", "primary": "rifle", "buy": "eco"},
    ])
    monkeypatch.setattr(utility, "player_names", lambda: {"p": "Player"})
    monkeypatch.setattr(utility, "operator_kills", lambda _map: pd.DataFrame(columns=["side", "series_id", "game_id", "round", "player_id"]))
    monkeypatch.setattr(utility, "_league_opening", lambda *_args: float("nan"))
    monkeypatch.setattr(utility, "op_team_shares", lambda _pr: [])

    profile = utility.operator_profile(pr, "synthetic", "defender", pr)

    assert profile.holders[0]["full_op_rounds"] == 1
    assert profile.holders[0]["full_rounds"] == 2


def test_defense_retake_counts_exclude_zero_alive_plants_for_subject_and_league(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda *_args: "A Site")
    subject = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "def", "side": "defender",
         "won": n == 1} for n in (1, 2, 3)
    ])
    league = pd.DataFrame([
        {"series_id": "l", "game_id": "lg", "round": n, "team_id": "league", "side": "defender",
         "won": n == 1} for n in (1, 2, 3)
    ])
    plants = pd.DataFrame([
        {"series_id": series, "game_id": game, "round": n, "team_id": f"atk-{series}",
         "t": 100, "x": 1, "y": 1}
        for series, game in (("s", "g"), ("l", "lg")) for n in (1, 2, 3)
    ])
    kill_rows = []
    for series, game, team, deaths in (("s", "g", "def", {1: 1, 2: 5, 3: 0}),
                                       ("l", "lg", "league", {1: 0, 2: 5, 3: 4})):
        for round_no, count in deaths.items():
            kill_rows.extend({"series_id": series, "game_id": game, "round": round_no, "t": 90,
                              "victim_id": f"{team}-{round_no}-{i}", "victim_team_id": team,
                              "victim_side": "defender"} for i in range(count))
    kills = pd.DataFrame(kill_rows)

    result = utility.post_plant(subject, plants, kills, "synthetic", "defender", pd.DataFrame(), league)
    site = result["sites"][0]
    assert (site["plants"], site["retake_plants"], site["left_out"], site["won"]) == (3, 2, 1, 1)
    assert site["league"] == {"won": 1, "total": 2, "share": 0.5}

    attack_subject = subject[subject.series_id == "s"].copy()
    attack_subject["side"] = "attacker"
    attack_subject["team_id"] = "atk-s"
    attack_plants = plants[plants.series_id == "s"]
    attack = utility.post_plant(attack_subject, attack_plants, kills, "synthetic", "attacker",
                                pd.DataFrame(), pd.DataFrame())["sites"][0]
    assert (attack["plants"], attack["retake_plants"], attack["left_out"]) == (3, 3, 0)

    positions = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": round_no, "player_id": f"d-{round_no}-{i}",
         "team_id": "def", "side": "defender", "dt": 0, "x": i, "y": 1}
        for round_no, count in ((1, 4), (3, 5)) for i in range(count)
    ])
    measured = utility.retake_setup(positions, plants[plants.series_id == "s"], subject,
                                    "synthetic", kills)
    assert measured["sites"][0]["plants"] == 2
    assert measured["sites"][0]["left_out"] == 1


def test_retake_rows_report_exclusions_without_saying_nobody_alive():
    report = _retake_report()
    section = scout._retakes_section(report)
    fact = next(line for line in scout.facts(report)["lines"] if line.startswith("[R1]"))

    assert "opponents planted in 21 of 71 defense rounds" in section
    assert "won 9 of 19 (47%; 2 plants with no defender alive left out)" in section
    assert "won 9 of 19 (47%; 2 plants with no defender alive left out)" in fact
    assert "nobody alive in" not in section.casefold()


def test_dark_cover_is_not_a_lineup_ability():
    assert "dark-cover" not in {ability for abilities in utility.THROWN.values() for ability in abilities}
    assert "dark-cover" not in utility.THROWN_FAMILY


def test_toxic_screen_reason_uses_point_to_line_distance_and_one_decisive_rate(monkeypatch):
    mine = _spot(x=2000, y=1500, line_aim=3, rounds=10, of_rounds=20)
    wall = _spot(x=1000, y=1000, line_aim=0, callout="B Main", rounds=83, of_rounds=100)
    monkeypatch.setattr(utility, "league_rate_counts", lambda *_args: (85, 100))

    item = scout._items([mine], [wall], pd.DataFrame(), pd.DataFrame())[0]

    assert item.layer == "standard"
    assert item.reason == ("Standard: its line runs 5 m from the league's wall at B Main, aim 3 degrees apart; "
                           "league here 85% (85 of 100 rounds)")
    assert item.reason.count("%") == 1
    report = scout.Report("Opponent scouting", "X", "Lotus defense", "lotus", [item], [], [], "", "",
                          side="defender")
    fact = next(line for line in scout.facts(report)["lines"] if line.startswith("[1]"))
    assert fact.count("league here 85%") == 1


def test_pistol_reports_tied_plant_zones_and_separates_round_two_and_three():
    rounds = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 1, "won": True},
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 2, "won": True, "buy": "full"},
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 3, "won": False, "buy": "eco"},
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 13, "won": False},
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 14, "won": False, "buy": "force"},
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": 15, "won": True, "buy": "full"},
    ])
    sequence = utility.pistol_sequence(rounds)
    won = scout._pistol_text(sequence, "after_won")

    assert "Round 2 after a won pistol: loadout worth 3,900+ in 1 of 1 (won 1)" in won
    assert "round 3: ecos in 1 of 1 (won 0)" in won

    data = {"rounds": 7, "won": 5, "plants": {"A": 3, "C": 3, "no plant": 1},
            "formations": {}, "most_sites": {}, "after_won": sequence["after_won"],
            "after_lost": sequence["after_lost"]}
    report = scout.Report("Opponent scouting", "X", "Lotus attack", "lotus", [], [], [], "", "",
                          side="attacker", pistol=data)
    expected = "planted most often at A and C (3 of 7 each)"
    assert expected in scout._pistol_section(report)
    assert expected in "\n".join(scout.facts(report)["lines"])
    assert expected in "\n".join(line["text"] for line in scout.game_plan(report))
    assert "Round 2 after a won pistol:" in scout._pistol_section(report).split("<p data-tag=\"P2\">")[1]


def test_defense_game_plan_uses_qualified_pistol_formation_instead_of_ultimate():
    report = scout.Report(
        kicker="Opponent scouting", title="X", subtitle="Lotus defense", map_name="lotus", items=[],
        agents=[], kpis=[], lead="", lead_note="", side="defender",
        formation={"total": 7, "top": [{"formation": "A1 B3 C1", "rounds": 4, "share": 4 / 7, "won": 2}],
                   "stacked": {"rounds": 4, "won": 2, "total": 7, "by_site": {"B": 4}}},
        pistol={"rounds": 7, "won": 2, "formations": {"A1 B3 C1": 4}, "most_sites": {},
                "after_won": {"rounds": 0, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}},
        ultimates={"rows": [{"player": "Player", "agent": "viper", "ability": "viper's pit",
                              "rounds": 5, "of_rounds": 7, "share": 5 / 7, "t_med": 40,
                              "zones": {"C": 5}, "after_plant": 0}], "missing": []},
    )

    plan = scout.game_plan(report)

    assert any(line["text"] == "Pistol: A1 B3 C1 in 4 of 7 defense pistols; won 2 of 7." for line in plan)
    assert "ultimates" not in [line["anchor"] for line in plan]


def test_stacks_name_the_site_in_section_game_plan_and_facts(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda _map, x, _y:
                        "A Main" if x < 3 else "A Link" if x < 4 else "B Main" if x < 20
                        else "C Site")
    samples = []
    for round_no, zones in ((1, [1, 2, 3, 10, 11]), (2, [10, 11, 12, 1, 20]),
                            (3, [20, 21, 22, 1, 2])):
        samples.extend({"series_id": "s", "game_id": "g", "round": round_no, "team_id": "t",
                        "player_id": f"p{round_no}-{i}", "x": x, "y": 0}
                       for i, x in enumerate(zones))
    rounds = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": n, "team_id": "t",
                            "won": n == 1} for n in (1, 2, 3)])
    formation = utility.formations(pd.DataFrame(samples), rounds, "synthetic")
    report = scout.Report("Opponent scouting", "X", "Lotus defense", "synthetic", [], [], [], "", "",
                          side="defender", formation=formation)

    expected = "3+ defenders on one site in 3 of 3 (100%): A 1, B 1, C 1"
    assert formation["stacked"]["by_site"] == {"A": 1, "B": 1, "C": 1}
    assert expected in scout._formation_section(report)
    assert "A player counts for a site when the callout carries its letter: A Main and A Link count for A." in scout._formation_section(report)
    assert expected in "\n".join(line["text"] for line in scout.game_plan(report))
    assert expected in "\n".join(scout.facts(report)["lines"])


def test_counter_uses_flank_and_variable_razorvine_landing_wording():
    spawn = _spot(ability="shear", callout="Attacker Spawn")
    razorvine = _spot(ability="razorvine", agent="vyse", aim=None, callout="C Site")

    assert utility.FAMILY["shear"] == "Trap or alarm"
    assert "do not flank through it alone" in scout._counter(spawn, "attacker")
    assert "lurk" not in scout.ABILITY_COUNTER[("attacker", "trapwire")][1].casefold()
    assert "flank through there" in scout.ABILITY_COUNTER[("attacker", "trapwire")][1].casefold()
    idea = scout._counter(razorvine, "defender")
    assert "where it lands varies, so check the vod rounds below for the spots" in idea.casefold()
    assert "clear the spot with utility" not in idea.casefold()


def test_new_roster_defense_plan_is_history_only_and_retakes_say_not_together():
    own = scout.Item(1, _spot(ability="trapwire", agent="cypher"), "own")
    report = scout.Report(
        "New roster scouting", "Player One / Player Two", "Lotus defense", "lotus", [own], [], [], "", "",
        side="defender", post_plant={"sites": [{"zone": "C", "plants": 21, "retake_plants": 19,
                                                   "left_out": 2, "total_rounds": 71, "won": 9,
                                                   "defuses": 8, "t_med": 48, "alive_threshold": 3,
                                                   "alive_high": {"rounds": 10, "won": 7},
                                                   "alive_low": {"rounds": 9, "won": 2},
                                                   "league": {"won": 7, "total": 22, "share": 7 / 22}}],
                      "no_plant": {"rounds": 16, "won": 13}},
        ultimates={"rows": [{"player": "Player", "agent": "jett", "ability": "blade storm",
                              "rounds": 3, "of_rounds": 10, "share": 0.3, "t_med": 30,
                              "zones": {"A": 3}, "after_plant": 0}], "missing": []},
    )

    plan = scout.game_plan(report)
    section = scout._retakes_section(report)

    assert [line["anchor"] for line in plan] == ["setups", "ultimates"]
    assert "With their previous teams, not together." in section
    assert section.count("With their previous teams, not together.") == 1


def test_site_guard_rejects_zero_percent_threshold_and_nobody_alive_retake_row(tmp_path):
    report_dir = tmp_path / "r"
    report_dir.mkdir()
    (report_dir / "bad.html").write_text(
        '<main data-kind="team" data-side="defender">'
        '<p>Other teams have one at 0% or more.</p>'
        '<section class="retakes"><div class="retake-row">nobody alive in 2</div></section>'
        '</main>', encoding="utf-8")

    problems = _check_site().problems(tmp_path)

    assert any("0% or more" in problem for problem in problems)
    assert any("nobody alive in" in problem for problem in problems)

def test_retake_result_reads_right_for_one_plant_and_for_no_retake():
    assert (scout._retake_result_text({"plants": 26, "retake_plants": 25, "left_out": 1, "won": 7})
            == "won 7 of 25 (28%; 1 plant with no defender alive left out)")
    assert (scout._retake_result_text({"plants": 2, "retake_plants": 0, "left_out": 2, "won": 0})
            == "no defender was alive at the 2 plants")
    assert scout._retake_result_text({"plants": 4, "won": 1}) == "won 1 of 4 (25%)"


def test_pistol_plants_with_an_unknown_site_never_lead_the_line():
    assert scout._pistol_plant_text({"rounds": 5, "plants": {"other": 3, "A": 2}})[1] == ""
    assert scout._pistol_plant_text({"rounds": 5, "plants": {"no plant": 5}})[1] == ""
