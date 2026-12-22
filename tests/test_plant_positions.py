import re

import pandas as pd

from carryover import scout, utility


def _round(number, team="attack", side="attacker"):
    return {"series_id": "s", "game_id": "g", "round": number, "team_id": team,
            "side": side, "won": number % 2 == 0}


def _plant(number, team, x=100):
    return {"series_id": "s", "game_id": "g", "round": number, "team_id": team,
            "t": 50, "x": x, "y": 0}


def _position(number, player, team, side, x, dt):
    return {"series_id": "s", "game_id": "g", "round": number, "player_id": player,
            "team_id": team, "side": side, "dt": dt, "t": 50 + dt, "x": x, "y": 0, "lag": 0}


def _callout_for_x(_map, x, _y):
    return {
        1: "C Mound", 2: "C Bend", 3: "C Lobby", 4: "B Main", 5: "A Main",
        6: "Mid Link", 100: "C Site", 200: "A Site",
    }[int(x)]


def test_after_plant_uses_snapshot_rounds_and_counts_callouts(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", _callout_for_x)
    rounds = pd.DataFrame([_round(n) for n in range(1, 6)])
    plants = pd.DataFrame([_plant(n, "attack") for n in range(1, 6)])
    positions = pd.DataFrame([
        _position(1, "a", "attack", "attacker", 1, 10),
        _position(1, "b", "attack", "attacker", 1, 10),
        _position(2, "a", "attack", "attacker", 2, 10),
        _position(3, "a", "attack", "attacker", 2, 10),
        _position(4, "a", "attack", "attacker", 3, 10),
    ])

    result = utility.after_plant(positions, plants, rounds, "lotus")

    site = result["sites"][0]
    assert site["zone"] == "C" and site["plants"] == 5
    assert site["measured"] == 4 and site["missing"] == 1
    assert site["mean_alive"] == 1.25
    assert site["callouts"] == [
        {"name": "C Bend", "rounds": 2},
        {"name": "C Lobby", "rounds": 1},
        {"name": "C Mound", "rounds": 1},
    ]
    assert {row["name"]: row["rounds"] for row in result["map"]} == {"C Bend": 2}


def test_retake_setup_counts_site_presence_and_other_zones(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", _callout_for_x)
    rounds = pd.DataFrame([_round(n, "defense", "defender") for n in range(1, 4)])
    plants = pd.DataFrame([_plant(n, "attack", 100) for n in range(1, 4)])
    positions = pd.DataFrame([
        _position(1, "a", "defense", "defender", 100, 0),
        _position(1, "b", "defense", "defender", 4, 0),
        _position(1, "c", "defense", "defender", 4, 0),
        _position(2, "a", "defense", "defender", 4, 0),
        _position(2, "b", "defense", "defender", 5, 0),
    ])

    result = utility.retake_setup(positions, plants, rounds, "lotus")

    site = result["sites"][0]
    assert site["zone"] == "C" and site["plants"] == 3
    assert site["measured"] == 2 and site["missing"] == 1
    assert site["mean_alive"] == 2.5
    assert site["on_site"] == 1
    assert site["others"] == [{"zone": "B", "rounds": 2}, {"zone": "A", "rounds": 1}]
    assert {row["name"]: row["rounds"] for row in result["map"]} == {"B Main": 2}


def test_missing_snapshot_rounds_stay_in_sample_denominator(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", _callout_for_x)
    attack_rounds = pd.DataFrame([_round(n) for n in range(1, 6)])
    attack_plants = pd.DataFrame([_plant(n, "attack") for n in range(1, 6)])
    empty = pd.DataFrame(columns=["series_id", "game_id", "round", "player_id", "team_id", "side",
                                  "dt", "x", "y", "lag"])

    attack = utility.after_plant(empty, attack_plants, attack_rounds, "lotus")

    assert attack["sites"][0]["plants"] == 5
    assert attack["sites"][0]["measured"] == 0
    assert attack["sites"][0]["missing"] == 5
    assert scout._afterplant_text(attack["sites"][0]) == "10 s after a plant at C: no positions recorded (0 of 5 plants)."

    defense_rounds = pd.DataFrame([_round(n, "defense", "defender") for n in range(1, 4)])
    defense_plants = pd.DataFrame([_plant(n, "attack") for n in range(1, 4)])
    defense = utility.retake_setup(empty, defense_plants, defense_rounds, "lotus")

    assert defense["sites"][0]["measured"] == 0
    assert defense["sites"][0]["missing"] == 3
    assert scout._retake_setup_text(defense["sites"][0]) == "Retake set-up: no positions recorded (0 of 3 plants)."


def test_a_round_with_nobody_alive_counts_as_zero_not_missing(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", _callout_for_x)
    rounds = pd.DataFrame([_round(n, "defense", "defender") for n in range(1, 4)])
    plants = pd.DataFrame([_plant(n, "attack") for n in range(1, 4)])
    positions = pd.DataFrame([
        _position(1, "a", "defense", "defender", 4, 0),
        _position(1, "b", "defense", "defender", 5, 0),
        _position(2, "z", "attack", "attacker", 100, 0),  # recorded, every defender already dead
    ])

    site = utility.retake_setup(positions, plants, rounds, "lotus")["sites"][0]

    assert (site["measured"], site["missing"], site["nobody"]) == (2, 1, 1)
    assert site["mean_alive"] == 1.0
    assert "1.0 defenders alive on average at the plant; at least one already" in scout._retake_setup_text(site)
    assert "nobody alive in" not in scout._retake_setup_text(site).casefold()


def test_position_lines_are_tagged_and_explain_missing_snapshots(monkeypatch):
    after = {"zone": "C", "plants": 5, "measured": 4, "missing": 1, "mean_alive": 1.25,
             "callouts": [{"name": "C Bend", "rounds": 2}, {"name": "C Lobby", "rounds": 1}]}
    attack = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
        items=[], agents=[], kpis=[], lead="", lead_note="", side="attacker",
        site_hits={"total": 5, "sites": [{"zone": "C", "plants": 5, "share": 1, "t_med": 50,
                                              "won": 3, "by_buy": {}, "after": after}],
                   "without": {"rounds": 0, "won": 0, "share": 0, "by_buy": {}}},
        post_plant={"sites": [{"zone": "C", "plants": 5, "total_rounds": 5, "won": 3,
                               "defuses": 0, "t_med": 50, "alive_threshold": 4,
                               "alive_high": {"rounds": 3, "won": 2}, "alive_low": {"rounds": 2, "won": 1},
                               "league": {"won": 1, "total": 2, "share": 0.5}}]},
    )
    monkeypatch.setattr(scout, "_league_after_plant", lambda _league: "league 50% won after a plant here (1 of 2)")

    attack_html = scout._site_hits_section(attack)
    attack_facts = scout.facts(attack)["lines"]

    assert 'data-tag="A1">[A1] 10 s after a plant at C (4 of 5 rounds; the other 1 ended sooner): ' in attack_html
    assert "1.2 attackers alive on average; at least one at C Bend in 2, C Lobby in 1 of 4." in attack_html
    assert any(line.startswith("[A1]") and "C Bend in 2, C Lobby in 1 of 4" in line for line in attack_facts)

    setup = {"zone": "C", "plants": 3, "measured": 2, "missing": 1, "mean_alive": 2.5,
             "on_site": 1, "others": [{"zone": "B", "rounds": 2}, {"zone": "A", "rounds": 1}]}
    defense = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus defense", map_name="lotus",
        items=[], agents=[], kpis=[], lead="", lead_note="", side="defender",
        post_plant={"sites": [{"zone": "C", "plants": 3, "total_rounds": 5, "won": 2,
                               "defuses": 1, "t_med": 50, "alive_threshold": 3,
                               "alive_high": {"rounds": 2, "won": 1}, "alive_low": {"rounds": 1, "won": 1},
                               "league": {"won": 1, "total": 3, "share": 1 / 3}, "retake_setup": setup}],
                    "no_plant": {"rounds": 2, "won": 1}},
    )
    defense_html = scout._retakes_section(defense)
    defense_facts = scout.facts(defense)["lines"]

    assert "Retake set-up (2 of 3 plants; 1 without positions): 2.5 defenders alive on average" in defense_html
    assert "at least one already in the C area in 1 of 2; at least one in the B area in 2, in the A area in 1 of 2." in defense_html
    assert any(line.startswith("[R1]") and "Retake set-up (2 of 3 plants" in line for line in defense_facts)


def test_position_map_draws_one_count_sized_marker_per_callout(monkeypatch):
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
        items=[], agents=[], kpis=[], lead="", lead_note="", side="attacker",
        post_plant={"position_map": {"callouts": [
            {"name": "C Mound", "rounds": 4, "by_site": {"C": 4}},
            {"name": "B Main", "rounds": 2, "by_site": {"B": 2}},
        ], "measured": 5, "missing": 1, "plants": 6}},
    )
    monkeypatch.setattr(scout.maps, "callouts", lambda _map: [
        {"name": "C Mound", "x": 30, "y": 40, "region": "Mound"},
        {"name": "B Main", "x": 50, "y": 60, "region": "Main"},
    ])
    monkeypatch.setattr(scout, "_uv", lambda _map, x, y: (x, y))
    monkeypatch.setattr(scout, "_callout_labels", lambda *_args: "")

    section = scout._pp_map(report, "floor.png", (0, 0, 100, 100), "attack")

    groups = re.findall(r'<g class="ppm [^"]+" data-callout="([^"]+)" data-rounds="(\d+)">(.*?)</g>',
                        section, re.S)
    assert [(name, int(rounds)) for name, rounds, _ in groups] == [("C Mound", 4), ("B Main", 2)]
    radii = [float(re.search(r'<circle[^>]* r="([\d.]+)"', group).group(1)) for _, _, group in groups]
    assert radii[0] > radii[1]
    assert section.count('class="ppm ') == 2
    assert "in 5 of 6 planted rounds: C Mound 4 (4 on C plants); B Main 2 (2 on B plants)." in section
    assert "data-player" not in section and "data-x" not in section and "data-y" not in section


def test_overlapping_markers_are_moved_apart():
    spots = [{"u": 50.0, "v": 50.0, "r": 5.0}, {"u": 50.0, "v": 53.0, "r": 4.0}, {"u": 80.0, "v": 80.0, "r": 3.0}]
    scout._separate(spots)
    assert abs(spots[1]["v"] - spots[0]["v"]) >= 9.5
    assert (spots[2]["u"], spots[2]["v"]) == (80.0, 80.0)


def test_position_map_uses_full_width_responsive_and_print_styles():
    assert ".ppgrid .screen { grid-column:1 / -1" in scout.CSS
    assert "@media (max-width: 1000px)" in scout.CSS
    assert "@media print" in scout.CSS
    assert ".ppm.site-a" in scout.CSS and ".ppm.site-b" in scout.CSS and ".ppm.site-c" in scout.CSS


def test_missing_position_cache_is_an_empty_table(monkeypatch, tmp_path):
    utility.plant_positions.cache_clear()
    monkeypatch.setattr(utility.config, "CACHE_DIR", tmp_path)

    positions = utility.plant_positions("lotus")

    assert positions.empty
    assert {"series_id", "round", "player_id", "dt", "x", "y", "team_id", "side"}.issubset(positions.columns)