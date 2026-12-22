import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import scout, utility


def _spot(*, ability="toxic-screen", x=1000, y=2000, aim=0, plants=None, rounds=10, of_rounds=20, without=None):
    return utility.Spot(
        agent="viper", ability=ability, x=x, y=y, rounds=rounds, of_rounds=of_rounds,
        callout="A Site", players=["Viper Player"], bands={"Buy phase": 1.0}, series=4,
        points=np.array([[x, y]]), near="A Site", line_aim=aim, plants=plants or {},
        plants_without=without or {},
    )


def test_attack_headline_uses_site_hits_and_self_scout_voice():
    hits = {
        "total": 76,
        "sites": [
            {"zone": "C", "plants": 36, "share": 36 / 76, "t_med": 43},
            {"zone": "A", "plants": 20, "share": 20 / 76, "t_med": 50},
            {"zone": "B", "plants": 5, "share": 5 / 76, "t_med": 60},
        ],
        "without": {"rounds": 15, "won": 3, "share": 15 / 76},
    }

    lead, note = scout._attack_lead("Cloud9 GC", "lotus", hits)
    self_lead, _ = scout._attack_lead("Cloud9 GC", "lotus", hits, self_scout=True)

    assert lead == ("Cloud9 GC plant C in 36 of 76 attack rounds on Lotus (47%), A in 20 and B in 5; "
                    "no plant in 15. C plants come at a median 0:43.")
    assert note == ""
    assert self_lead.startswith("Opponents can see that we plant C in 36 of 76 attack rounds")


def test_plant_tell_compares_with_and_without_in_setup_and_lineup_lines():
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
        items=[scout.Item(1, _spot(plants={"C": 6, "A": 2, "no plant": 2},
                                   without={"C": 2, "A": 6, "no plant": 2}), "own")],
        agents=[], kpis=[], lead="", lead_note="", side="attacker",
    )
    lineup = utility.Lineup(
        agent="viper", ability="poison-cloud", x=1000, y=2000, angle=0, rounds=10, of_rounds=20,
        t_med=5, callout="A Site", toward="", players=["Viper Player"], series=4,
        points=np.zeros((1, 2)), plants={"C": 5, "A": 3, "no plant": 2},
        plants_without={"C": 5, "A": 3, "no plant": 2},
    )
    report.lineups = [lineup]

    setup_row = scout._rows(report)
    lineup_row = scout._lineup_rows(report)
    facts = "\n".join(scout.facts(report)["lines"])

    assert ("Rounds with it: planted C 6, planted A 2, no plant 2 · points to C: planted there in 6 of 10 with it, "
            "2 of 10 without") in setup_row
    assert "Rounds with it: planted C 5, planted A 3, no plant 2 · no clear tell" in lineup_row
    assert "points to C: planted there in 6 of 10 with it, 2 of 10 without" in facts
    assert "Rounds with it: planted C 5, planted A 3, no plant 2 · no clear tell" in facts
    assert "default, not a tell" not in setup_row + lineup_row + facts


def test_spots_carry_plant_zones_from_the_round_context(monkeypatch):
    rounds = pd.DataFrame([
        {"series_id": f"s{n}", "game_id": f"g{n}", "round": 1, "player_id": "p", "team_id": "t",
         "agent": "viper", "buy": "full", "won": True, "plant": plant}
        for n, plant in enumerate(("C", "C", "no plant"))
    ])
    casts = pd.DataFrame([
        {"series_id": f"s{n}", "game_id": f"g{n}", "round": 1, "player_id": "p", "team_id": "t",
         "agent": "viper", "ability": "toxic-screen", "x": 1000, "y": 2000,
         "view_x": 1, "view_y": 0, "t": -5}
        for n in range(3)
    ])
    casts.attrs["map"] = "lotus"
    monkeypatch.setattr(utility, "_context", lambda rows: rows[["game_id", "player_id"]].drop_duplicates()
                        .assign(own_team="t", comp="viper", patch="11.0"))
    monkeypatch.setattr(utility, "player_names", lambda: {"p": "Player One"})
    monkeypatch.setattr(utility, "_vod", lambda rows: [])
    monkeypatch.setattr(utility.maps, "callout", lambda *args, **kwargs: "A Site")

    spots = utility.spots(casts, rounds)

    assert len(spots) == 1
    assert spots[0].plants == {"C": 2, "no plant": 1}


def test_toxic_screen_counter_uses_plant_pattern_not_crossing_assumption():
    tell = _spot(plants={"C": 7, "A": 2, "no plant": 1}, without={"C": 3, "A": 5, "no plant": 2})
    default = _spot(plants={"C": 5, "A": 3, "no plant": 2}, without={"C": 4, "A": 4, "no plant": 2})

    assert ("Their rounds with it point to C: planted there in 7 of 10 with it, 3 of 10 without"
            in scout._counter(tell, "attacker"))
    assert "expect them to cross behind it" not in scout._counter(tell, "attacker").casefold()
    assert "no clear tell" in scout._counter(default, "attacker")


def test_toxic_screen_is_same_wall_by_position_and_aim_for_shared_own_rule():
    spot = _spot(x=1000, aim=0)
    same = _spot(x=2400, aim=19)
    different_angle = _spot(x=2400, aim=21)
    far = _spot(x=2501, aim=0)
    different_ability = _spot(ability="snake-bite", x=1000, aim=0)

    assert scout._same_setup(spot, same)
    assert not scout._same_setup(spot, different_angle)
    assert not scout._same_setup(spot, far)
    assert not scout._same_setup(spot, different_ability)
    assert not scout._is_own(spot, [same], 0.05)
    assert scout._is_own(spot, [different_ability], 0.05)
    assert not scout._is_own(spot, [], 0.30)


def test_toxic_screen_league_rate_uses_wall_distance_and_direction():
    rounds = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "agent": "viper"}
        for n in range(1, 5)
    ])
    casts = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "agent": "viper", "ability": "toxic-screen",
         "x": 2400, "y": 2000, "view_x": math.cos(math.radians(19)), "view_y": math.sin(math.radians(19))},
        {"series_id": "s", "game_id": "g", "round": 2, "agent": "viper", "ability": "toxic-screen",
         "x": 1000, "y": 2000, "view_x": math.cos(math.radians(20)), "view_y": math.sin(math.radians(20))},
        {"series_id": "s", "game_id": "g", "round": 3, "agent": "viper", "ability": "toxic-screen",
         "x": 2400, "y": 2000, "view_x": math.cos(math.radians(21)), "view_y": math.sin(math.radians(21))},
        {"series_id": "s", "game_id": "g", "round": 4, "agent": "viper", "ability": "toxic-screen",
         "x": 2501, "y": 2000, "view_x": 1, "view_y": 0},
    ])

    assert utility.league_rate(_spot(), casts, rounds) == 0.5


def test_opening_kill_uses_first_event_then_row_order_for_timestamp_ties():
    rows = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "t": 10, "killer_id": "first"},
        {"series_id": "s", "game_id": "g", "round": 1, "t": 10, "killer_id": "trade"},
        {"series_id": "s", "game_id": "g", "round": 1, "t": 12, "killer_id": "later"},
        {"series_id": "s", "game_id": "g", "round": 2, "t": 20, "killer_id": "next"},
    ])

    first = utility.opening_kills(rows)

    assert first.killer_id.tolist() == ["first", "next"]


def test_first_duels_counts_round_outcomes_timing_calls_and_league(monkeypatch):
    openings = []
    for round_no, role, time, x in (
            (1, "kill", 10, 10), (2, "death", 25, 500), (3, "kill", 30, 20),
            (4, "death", 15, 510), (5, "kill", 8, 30)):
        killer_team, victim_team = ("t1", "t2") if role == "kill" else ("t2", "t1")
        killer_side, victim_side = ("defender", "attacker") if role == "kill" else ("attacker", "defender")
        openings.append({"series_id": "s1", "game_id": "g1", "round": round_no, "t": time,
                         "killer_id": "p1" if role == "kill" else f"enemy{round_no}",
                         "victim_id": f"enemy{round_no}" if role == "kill" else "p1",
                         "killer_team_id": killer_team, "victim_team_id": victim_team,
                         "killer_side": killer_side, "victim_side": victim_side,
                         "killer_x": x, "killer_y": 0, "victim_x": x + 500, "victim_y": 0})
    openings += [
        {"series_id": "league", "game_id": "lg", "round": 1, "t": 5, "killer_id": "l1", "victim_id": "x1",
         "killer_team_id": "t2", "victim_team_id": "t1", "killer_side": "defender", "victim_side": "attacker",
         "killer_x": 1, "killer_y": 0, "victim_x": 0, "victim_y": 0},
        {"series_id": "league", "game_id": "lg", "round": 2, "t": 25, "killer_id": "l2", "victim_id": "x2",
         "killer_team_id": "t2", "victim_team_id": "t1", "killer_side": "defender", "victim_side": "attacker",
         "killer_x": 1, "killer_y": 0, "victim_x": 0, "victim_y": 0},
    ]
    pr = pd.DataFrame([
        {"series_id": "s1", "game_id": "g1", "round": n, "player_id": player,
         "team_id": "t1", "side": "defender"}
        for n in range(1, 6) for player in ("p1", "bench")
    ])
    team_rounds = pd.DataFrame([
        {"series_id": "s1", "game_id": "g1", "round": n, "team_id": "t1", "won": n in (1, 2, 3)}
        for n in range(1, 6)
    ])
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "A Site" if x < 100 else "B Main")

    result = utility.first_duels(pd.DataFrame(openings), pr, team_rounds, "lotus", {"p1": "Player One"}, "defender")
    player = result["players"][0]

    assert player["name"] == "Player One"
    assert (player["kills"], player["deaths"], player["duels"]) == (3, 2, 5)
    assert player["t_med"] == 15
    assert player["kill_round_wins"] == 2 and player["death_round_wins"] == 1
    assert player["kill_bands"]["0-20 s"] == [2, 3]
    assert player["death_bands"]["20-40 s"] == [1, 2]
    assert result["left_out"] == 1
    assert result["league"]["0-20 s"] == [1, 2]
    section_report = scout.Report("Opponent scouting", "X", "Lotus", "lotus", [], [], [], "", "",
                                  duels=result)
    assert "[D1]" in scout._first_duels_section(section_report)
    assert "[D1] Player One" in "\n".join(scout.facts(section_report)["lines"])


def test_pistol_followups_include_round_two_after_a_lost_pistol():
    rows = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "team_id": "t", "round": n,
         "side": "attacker", "won": won, "buy": buy, "plant": "C" if n == 1 else "no plant"}
        for n, won, buy in (
            (1, False, "pistol"), (2, True, "force"), (3, False, "full"),
            (13, True, "pistol"), (14, True, "full"), (15, False, "force"))
    ])

    sequence = utility.pistol_sequence(rows)

    assert (sequence["rounds"], sequence["won"]) == (2, 1)
    assert sequence["plants"] == {"C": 1, "no plant": 1}
    assert sequence["after_lost"]["rounds"] == 2
    assert sequence["after_lost"]["buys"]["force"] == [1, 1]
    assert sequence["after_won"]["buys"]["full"] == [1, 1]
    report = scout.Report("Opponent scouting", "X", "Lotus", "lotus", [], [], [], "", "",
                          side="attacker", pistol=sequence)
    assert "Pistol and the two rounds after" in scout._pistol_section(report)
    assert "[P2] Round 2 after a won pistol" in "\n".join(scout.facts(report)["lines"])


def test_site_hits_keep_buy_specific_counts_for_filtering(monkeypatch):
    rounds = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "won": n in (1, 3), "buy": buy}
        for n, buy in ((1, "full"), (2, "eco"), (3, "full"), (4, "eco"))
    ])
    plants = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "t": 50 + n,
         "x": 100 if n == 1 else 900, "y": 0}
        for n in (1, 2, 3)
    ])
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "A Site" if x < 500 else "B Site")

    hits = utility.site_hits(plants, rounds, "lotus")
    site_a = next(row for row in hits["sites"] if row["zone"] == "A")

    assert site_a["by_buy"]["full"] == [1, 2, 1, 51.0]
    assert site_a["by_buy"]["eco"] == [0, 2, 0, 0]
    assert hits["without"]["by_buy"]["eco"] == [1, 2, 0, 0]


def test_counter_and_outcome_wording_for_attack_spawn_and_missing_control():
    spawn = _spot(ability="shear")
    spawn.callout = "Attacker Spawn"
    flank = scout._counter(spawn, "attacker")
    assert flank == "It watches the flank at Attacker Spawn: do not flank through it alone; clear it with utility or two players (10 of 20 rounds with Viper)."
    assert "rotat" not in flank.casefold()
    assert scout._outcome_text((8, 8, 0, 0)) == "used in every round: nothing to compare"
    assert scout._outcome_text((12, 20, 2, 7)) == "too few rounds without it to compare"


def test_operator_counts_and_angle_citation_labels_match_facts():
    angle = utility.OpAngle(frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
                            players=["Holder"], x=100, y=0, vx=900, vy=0)
    op = utility.OpProfile(holders=[], spots=[], league_share=0.032, rounds=10, angles=[angle],
                           league_op_rounds=32, league_rounds=1000)
    report = scout.Report("Opponent scouting", "X", "Lotus", "lotus", [], [], [], "", "", op=op)

    facts = "\n".join(scout.facts(report)["lines"])
    assert "an average player holds it" not in facts
    assert "No other team had at least 20 defense rounds here" in facts
    assert "[O1] Operator angle" in facts
    assert "[A1] Operator angle" not in facts


def test_period_and_latest_match_use_game_dates(monkeypatch):
    games = pd.DataFrame({"date": ["2026-09-02", "2026-09-03"]}, index=["g1", "g2"])
    monkeypatch.setattr(utility, "games_meta", lambda: games)
    pr = pd.DataFrame({"game_id": ["g1", "g2"], "date": ["2026-09-02", "2026-09-04"]})

    assert scout._span(pr) == "2 Sep 2026 to 3 Sep 2026"
    assert scout._latest_match(pr) == "3 Sep 2026"


def test_wall_rule_is_explained_in_key_and_method_notes():
    assert "15 m" in scout.TAG_HELP["standard"] and "20 degrees" in scout.TAG_HELP["standard"]
    assert any("Toxic Screen" in line and "15 m" in line and "20 degrees" in line for line in scout.method_notes())


def test_defense_headline_strictly_prefers_readable_established_setup():
    noisy = _spot(ability="razorvine", rounds=30, of_rounds=40)
    noisy.aim_spread = 90
    readable = _spot(ability="trapwire", rounds=29, of_rounds=40)
    readable.agent = "cypher"
    readable.outcome = {"11.0|full": [11, 30, 22, 41]}
    items = [scout.Item(1, noisy, "own"), scout.Item(2, readable, "own")]

    lead, note = scout._lead("Team X", "lotus", items)

    assert "Cypher's Trapwire" in lead
    assert note.startswith("With Cypher's Trapwire they won 11 of 30 rounds, 22 of 41 without it.")


def test_site_guard_requires_review_sections_and_buy_filter_counts(tmp_path):
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_review", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = tmp_path / "r"
    report.mkdir()
    (report / "missing.html").write_text('<main data-kind="team" data-side="defender"></main>', encoding="utf-8")

    problems = module.problems(tmp_path)
    assert any("First duels section is missing" in problem for problem in problems)
    assert any("pistol sequence section is missing" in problem for problem in problems)