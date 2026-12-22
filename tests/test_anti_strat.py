import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import scout, utility


def _round(series, game, number, team, side, won=False, buy="full"):
    return {"series_id": series, "game_id": game, "round": number, "team_id": team,
            "side": side, "won": won, "buy": buy, "agent": "fade"}


def _plant(series, game, number, team, t=100, x=900):
    return {"series_id": series, "game_id": game, "round": number, "team_id": team,
            "t": t, "x": x, "y": 0}


def _cast(series, game, number, team, agent, ability, t, x=900, slot="ABILITY"):
    return {"series_id": series, "game_id": game, "round": number, "team_id": team,
            "side": "attacker", "player_id": f"{team}-{agent}", "agent": agent,
            "ability": ability, "slot": slot, "t": t, "x": x, "y": 0}


def test_executes_filter_window_buy_type_share_order_and_league_rate(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "C Lobby" if x > 800 else "C Main")
    rounds = pd.DataFrame([
        _round("s", "g", n, "subject", "attacker", buy="eco" if n == 6 else "full")
        for n in range(1, 7)
    ])
    plants = pd.DataFrame([_plant("s", "g", n, "subject") for n in range(1, 7)])
    casts = pd.DataFrame([
        _cast("s", "g", n, "subject", "fade", "prowler", t)
        for n, t in ((1, 82), (2, 82), (3, 82), (4, 74), (5, -1), (6, 82))
    ] + [
        _cast("s", "g", n, "subject", "omen", "paranoia", 85)
        for n in (1, 2)
    ] + [
        _cast("s", "g", n, "subject", "omen", "dark-cover", 86)
        for n in (1, 3)
    ])
    league_rounds = pd.DataFrame([
        _round("l", "lg", n, "league", "attacker") for n in range(1, 3)
    ])
    league_plants = pd.DataFrame([_plant("l", "lg", n, "league") for n in (1, 2)])
    league_casts = pd.DataFrame([_cast("l", "lg", 1, "league", "fade", "prowler", 82)])

    result = utility.executes(plants, casts, rounds, "lotus", league_plants, league_casts, league_rounds)

    site = result["sites"][0]
    assert site["zone"] == "C" and site["plants"] == 5
    assert [(pair["agent"], pair["ability"]) for pair in site["pairs"]] == [
        ("fade", "prowler"), ("omen", "paranoia"), ("omen", "dark-cover")]
    assert [pair["count"] for pair in site["pairs"]] == [3, 2, 2]
    assert site["pairs"][0]["median_before"] == 18
    assert site["pairs"][0]["callout"] == "C Lobby"
    assert site["pairs"][0]["league"] == {"count": 1, "total": 2, "share": 0.5}
    assert site["opening_call"] == {"agent": "fade", "ability": "prowler", "count": 3}


def test_execute_opening_call_ties_use_earlier_median_then_name(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda *args: "A Main")
    rounds = pd.DataFrame([_round("s", "g", n, "t", "attacker") for n in range(1, 6)])
    plants = pd.DataFrame([_plant("s", "g", n, "t", x=100) for n in range(1, 6)])
    casts = pd.DataFrame([
        _cast("s", "g", n, "t", agent, ability, t, x=100)
        for n, agent, ability, t in (
            (1, "fade", "prowler", 80), (1, "omen", "paranoia", 90),
            (2, "fade", "prowler", 80), (2, "omen", "paranoia", 90),
            (3, "omen", "paranoia", 90), (4, "omen", "paranoia", 90),
        )
    ])

    earlier = utility.executes(plants, casts, rounds, "lotus")["sites"][0]
    assert earlier["opening_call"] == {"agent": "fade", "ability": "prowler", "count": 2}

    casts.loc[casts.ability == "prowler", "t"] = 85
    casts.loc[casts.ability == "paranoia", "t"] = 85
    tied = utility.executes(plants, casts, rounds, "lotus")["sites"][0]
    assert tied["opening_call"] == {"agent": "fade", "ability": "prowler", "count": 2}


def test_execute_caps_the_list_and_keeps_small_sites_as_too_few(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "B Main")
    rounds = pd.DataFrame([_round("s", "g", n, "t", "attacker") for n in range(1, 6)])
    plants = pd.DataFrame([_plant("s", "g", n, "t", x=100) for n in range(1, 6)])
    casts = pd.DataFrame([
        _cast("s", "g", n, "t", agent, f"ability-{agent}", 80 + i, x=100)
        for n in range(1, 6) for i, agent in enumerate(
            ("fade", "omen", "sova", "skye", "jett", "viper", "yoru"))
    ])

    result = utility.executes(plants, casts, rounds, "lotus")

    assert len(result["sites"][0]["pairs"]) == utility.EXEC_TOP
    assert result["sites"][0]["pairs"][0]["agent"] == "fade"
    small = utility.executes(plants.iloc[:4], casts, rounds.iloc[:4], "lotus")
    assert small["sites"] == []
    assert small["too_few"] == [{"zone": "B", "plants": 4}]


def test_post_plant_counts_alive_defuses_league_and_no_plant(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "C Site")
    subject = pd.DataFrame([
        _round("s", "g", 1, "def", "defender", won=False),
        _round("s", "g", 2, "def", "defender", won=True),
        _round("s", "g", 3, "def", "defender", won=True),
        _round("s", "g", 4, "def", "defender", won=True),
    ])
    plants = pd.DataFrame([_plant("s", "g", n, "atk", t=100) for n in (1, 2, 3)])
    kills = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "t": 90, "victim_id": "d1",
         "victim_team_id": "def", "victim_side": "defender"},
        {"series_id": "s", "game_id": "g", "round": 1, "t": 95, "victim_id": "d3",
         "victim_team_id": "def", "victim_side": "defender"},
        {"series_id": "s", "game_id": "g", "round": 1, "t": 100, "victim_id": "d2",
         "victim_team_id": "def", "victim_side": "defender"},
        *[{"series_id": "s", "game_id": "g", "round": 3, "t": t, "victim_id": f"d{i}",
           "victim_team_id": "def", "victim_side": "defender"} for i, t in enumerate((20, 30, 40, 50), 1)],
    ])
    defuses = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": 1,
                             "team_id": "def", "side": "defender", "player_id": "d1"}])
    league_rounds = pd.DataFrame([
        _round("l", "lg", n, "league", "defender", won=n == 1) for n in (1, 2, 3)
    ])
    league_plants = pd.DataFrame([_plant("l", "lg", n, "enemy") for n in (1, 2, 3)])

    all_plants = pd.concat([plants, league_plants], ignore_index=True)
    result = utility.post_plant(subject, all_plants, kills, "lotus", "defender", defuses, league_rounds)

    site = result["sites"][0]
    assert (site["plants"], site["won"], site["defuses"], site["t_med"]) == (3, 2, 1, 100)
    assert site["alive_high"] == {"rounds": 1, "won": 1}
    assert site["alive_low"] == {"rounds": 2, "won": 1}
    assert site["league"] == {"won": 1, "total": 3, "share": 1 / 3}
    assert result["no_plant"] == {"rounds": 1, "won": 1}


def test_post_plant_attack_splits_at_four_alive(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda *args: "A Site")
    rounds = pd.DataFrame([_round("s", "g", n, "atk", "attacker", won=n == 1) for n in (1, 2)])
    plants = pd.DataFrame([_plant("s", "g", n, "atk", t=100, x=100) for n in (1, 2)])
    kills = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 2, "t": 99, "victim_id": "a1",
         "victim_team_id": "atk", "victim_side": "attacker"}
    ])

    result = utility.post_plant(rounds, plants, kills, "lotus", "attacker", pd.DataFrame(), pd.DataFrame())

    assert result["sites"][0]["alive_high"] == {"rounds": 2, "won": 1}
    assert result["sites"][0]["alive_low"] == {"rounds": 0, "won": 0}


def test_ultimates_summarize_zones_plant_timing_and_unrecorded_agents(monkeypatch):
    def callout(map_name, x, y):
        return ("A Site" if x < 200 else "B Main" if x < 400 else "C Site" if x < 600
                else "Mid" if x < 800 else "Attacker Spawn")

    monkeypatch.setattr(utility.maps, "callout", callout)
    pr = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "side": "attacker",
         "player_id": "p", "agent": "viper"} for n in (1, 2, 3)
    ] + [
        {"series_id": "s", "game_id": "g", "round": 1, "team_id": "t", "side": "attacker",
         "player_id": "q", "agent": "neon"}
    ])
    casts = pd.DataFrame([
        _cast("s", "g", 1, "t", "viper", "viper's pit", -4, x=100, slot="ULTIMATE"),
        _cast("s", "g", 2, "t", "viper", "viper's pit", 60, x=300, slot="ULTIMATE"),
        _cast("s", "g", 3, "t", "viper", "viper's pit", 80, x=500, slot="ULTIMATE"),
        _cast("s", "g", 4, "t", "viper", "viper's pit", 40, x=700, slot="ULTIMATE"),
        _cast("s", "g", 5, "t", "viper", "viper's pit", 70, x=900, slot="ULTIMATE"),
    ])
    casts["player_id"] = "p"
    pr.loc[len(pr)] = {"series_id": "s", "game_id": "g", "round": 4, "team_id": "t", "side": "attacker",
                       "player_id": "p", "agent": "viper"}
    pr.loc[len(pr)] = {"series_id": "s", "game_id": "g", "round": 5, "team_id": "t", "side": "attacker",
                       "player_id": "p", "agent": "viper"}
    plants = pd.DataFrame([_plant("s", "g", n, "t", t=50, x=100) for n in range(1, 6)])

    result = utility.ultimates(casts, pr, plants, "lotus", {"p": "Sarie", "q": "Neon Player"},
                               "attacker", {"viper"})

    row = result["rows"][0]
    # The buy-phase record (round 1, t = -4) is left out and counted apart.
    assert row["rounds"] == 4 and row["of_rounds"] == 5 and row["t_med"] == 65
    assert row["zones"] == {"B": 1, "C": 1, "Mid": 1, "other": 1}
    assert row["after_plant"] == 3
    assert result["buy_phase"] == 1
    assert result["missing"] == [{"player": "Neon Player", "agent": "neon"}]
    assert scout._ultimate_time(-5) == "before the round"


def test_anti_strat_facts_have_citation_tags_and_rendered_sections(monkeypatch, tmp_path):
    assert scout._ability_text("viper's-pit") == "Viper's Pit"
    assert scout._ability_text("from-the-shadows") == "From the Shadows"
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
        items=[], agents=[], kpis=[("3 of 5", "Attack rounds won", "60%")],
        lead="Team X planted C in 5 of 5 attack rounds.", lead_note="",
        side="attacker", executes={"sites": [{"zone": "C", "plants": 5, "pairs": [],
                                                "opening_call": {"agent": "fade", "ability": "prowler", "count": 3}}],
                                    "too_few": []},
        post_plant={"sites": [{"zone": "C", "plants": 5, "won": 3, "total_rounds": 5,
                               "defuses": 0, "t_med": 50, "alive_threshold": 4,
                               "alive_high": {"rounds": 3, "won": 2}, "alive_low": {"rounds": 2, "won": 1},
                               "league": {"won": 1, "total": 2, "share": 0.5},
                               "after": {"zone": "C", "plants": 5, "measured": 4, "missing": 1,
                                         "mean_alive": 3.25, "callouts": [{"name": "C Mound", "rounds": 3}]}}],
                    "no_plant": {"rounds": 1, "won": 1},
                    "position_map": {"callouts": [], "measured": 4, "missing": 1, "plants": 5}},
        site_hits={"total": 5, "sites": [{"zone": "C", "plants": 5, "share": 1.0, "t_med": 50,
                                           "won": 3, "by_buy": {}}],
                   "without": {"rounds": 0, "won": 0, "share": 0.0, "by_buy": {}}},
        ultimates={"rows": [{"player": "Sarie", "agent": "viper", "ability": "viper's pit",
                              "rounds": 2, "of_rounds": 5, "share": 0.4, "t_med": 50,
                              "zones": {"B": 2}, "after_plant": 1}], "missing": []},
        # the old "came first" call is gone, so the second Game plan line now comes from a site call
        site_calls={"total": 5, "base": {"C": 5}, "no_call": [], "against": None, "calls": [
            {"signal": "position|3|C|20", "kind": "position", "zone": "C", "count": 3, "t": 20, "agent": "",
             "ability": "", "rounds": 4, "plants": {"C": 4}, "k": 4, "share": 1.0, "base_k": 5, "base_share": 1.0,
             "league": {"k": 6, "n": 10, "share": 0.6, "same_signal": True}, "expected": 16 / 24}]},
    )
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda *args: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda *args: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))
    report.pistol = {"rounds": 2, "won": 1, "plants": {"C": 1, "no plant": 1}, "formations": {}, "most_sites": {},
                     "after_won": {"rounds": 0, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}}
    page = scout.render(report)
    facts = scout.facts(report)

    assert 'class="executes"' in page and 'data-tag="E1"' in page
    assert 'data-tag="H1"' in page and "Won after the plant with 4+ alive: 2 of 3; with 3 or fewer: 1 of 2" in page
    rows = page.split('<section class="sitehits">', 1)[1].split("</section>", 1)[0]
    assert rows.count("won 3 of 5") == 1  # the site row states its win count once
    assert 'class="ultimates"' in page and 'data-tag="U1"' in page
    execute_fact = next(line for line in facts["lines"] if line.startswith("[E1]"))
    assert "came first" not in execute_fact and "Call the" not in execute_fact
    assert "it came first in" not in page
    assert any(line.startswith("[U1]") for line in facts["lines"])
    assert any(line.startswith("[H1]") and "league 50% won after a plant here (1 of 2)" in line
               for line in facts["lines"])
    assert any(line.startswith("[A1]") and "3.2 attackers alive" in line for line in facts["lines"])
    assert 'class="plant-position-map"' in page and 'class="ppalt"' in page

    defense = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus defense", map_name="lotus",
        items=[], agents=[], kpis=[], lead="", lead_note="", side="defender",
        post_plant={"sites": [{"zone": "C", "plants": 3, "total_rounds": 5, "won": 2,
                               "defuses": 1, "t_med": 100, "alive_threshold": 3,
                               "alive_high": {"rounds": 2, "won": 1}, "alive_low": {"rounds": 1, "won": 1},
                               "league": {"won": 1, "total": 3, "share": 1 / 3}}],
                    "no_plant": {"rounds": 2, "won": 1}},
    )
    defense_facts = scout.facts(defense)
    assert any(line.startswith("[R1]") for line in defense_facts["lines"])
    assert any(line.startswith("[R0]") for line in defense_facts["lines"])
    assert any(line.startswith("[R1]") and "Their C retake: 2 of 3, above the league's 33%." in line
               and "won 2 of 3 (67%), 1 by defuse" in line for line in defense_facts["lines"])
    assert 'data-tag="R1"' in scout._retakes_section(defense)

    folder = tmp_path / "r"
    folder.mkdir()
    (folder / "x.html").write_text(page, encoding="utf-8")
    (folder / "x.json").write_text(json.dumps(facts), encoding="utf-8")
    checker_path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_anti_strat", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    assert checker.problems(tmp_path) == []
    (folder / "x.html").write_text(
        page.replace('<section class="plant-position-map">',
                     '<section class="plant-position-map"><i data-player="p" data-x="12"></i>'),
        encoding="utf-8",
    )
    assert any("plant-position map contains raw position records" in problem
               for problem in checker.problems(tmp_path))


def test_site_guard_rejects_unscoped_execute_percent_and_causal_win_wording(tmp_path):
    checker_path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_anti_strat_bad", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    report = tmp_path / "r"
    report.mkdir()
    (report / "attack.html").write_text(
        '<main data-kind="team" data-side="attacker"><div class="figs">Attack rounds won</div>'
        '<section class="executes"><p>League share 40%.</p><p>won 1 of 2 rounds because of this execute.</p></section>'
        '<section class="ultimates"></section><section class="sitehits">'
        '<div class="sitehit-row" data-sitebuy="{}">2 of 2 attack rounds (100%); won 1 of 2 (50%)</div>'
        '</section><section class="firstduels"></section><section class="pistols"></section></main>',
        encoding="utf-8",
    )

    problems = checker.problems(tmp_path)

    assert any("execute percentage lacks round counts" in problem for problem in problems)
    assert any("win figure is framed as causal" in problem for problem in problems)

def test_retake_defuses_named_only_when_they_differ_from_wins():
    assert scout._defuse_text({"won": 7, "defuses": 7}) == ", each by a defuse"
    assert scout._defuse_text({"won": 4, "defuses": 3}) == ", 3 by defuse"
    assert scout._defuse_text({"won": 0, "defuses": 0}) == ""


def test_execute_keeps_the_most_frequent_pairs_then_orders_by_time(monkeypatch):
    monkeypatch.setattr(utility, "EXEC_TOP", 2)
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "C Site")
    monkeypatch.setattr(utility, "round_plants", lambda events, map_name: events.assign(plant="C")[
        [c for c in ("series_id", "game_id", "round", "team_id") if c in events] + ["plant"]])
    plants = pd.DataFrame([_plant("s", "g", n, "t", t=50, x=100) for n in range(1, 6)])
    rounds = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "buy": "full"}
                           for n in range(1, 6)])
    casts = []
    for n in range(1, 6):
        casts.append(_cast("s", "g", n, "t", "omen", "dark-cover", 40))      # 5 of 5, 10 s before
        casts.append(_cast("s", "g", n, "t", "fade", "prowler", 30))         # 5 of 5, 20 s before
    for n in range(1, 4):
        casts.append(_cast("s", "g", n, "t", "sova", "recon-bolt", 26))      # 3 of 5, 24 s before
    result = utility.executes(plants, pd.DataFrame(casts), rounds, "lotus")
    pairs = result["sites"][0]["pairs"]
    assert [(p["agent"], p["ability"]) for p in pairs] == [("fade", "prowler"), ("omen", "dark-cover")]
