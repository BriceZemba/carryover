import math
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import scout, utility


def _check_site():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_tactical", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spot(*, agent="vyse", ability="razorvine", rounds=3, of_rounds=10, series=2,
          x=1000, y=2000, aim=0, spread=0, toward="A Hut", outcome=None):
    return utility.Spot(
        agent=agent, ability=ability, x=x, y=y, rounds=rounds, of_rounds=of_rounds,
        callout="A Site", players=["Player One"], bands={"Buy phase": 1.0}, series=series,
        points=np.array([[x, y]]), near="A Site, toward A Hut", aim=aim, aim_spread=spread,
        toward=toward, outcome=outcome or {},
    )


def _report(items=None, lineups=None, op=None):
    return scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Lotus report", map_name="lotus",
        items=items or [], agents=[{"agent": "vyse", "rounds": 20, "series": 4, "players": "Player One"}],
        kpis=[("33 of 71", "Defense rounds won", "46%; league defense here 48%")],
        lead="", lead_note="", lineups=lineups or [], op=op,
    )


def _spot_inputs(angles):
    rounds, casts = [], []
    for i, angle in enumerate(angles):
        series, game, round_no, player = f"s{i}", f"g{i}", 1, "p"
        rounds.append({"series_id": series, "game_id": game, "round": round_no, "player_id": player,
                       "team_id": "t", "side": "defender", "agent": "vyse", "buy": "full", "won": i % 2 == 0})
        radians = math.radians(angle)
        casts.append({"series_id": series, "game_id": game, "round": round_no, "player_id": player,
                      "team_id": "t", "agent": "vyse", "ability": "razorvine", "x": 1000, "y": 2000,
                      "view_x": math.cos(radians), "view_y": math.sin(radians), "t": -5})
    frame = pd.DataFrame(casts)
    frame.attrs["map"] = "lotus"
    return frame, pd.DataFrame(rounds)


def _patch_spot_data(monkeypatch):
    def context(rounds):
        return (rounds[["game_id", "player_id"]].drop_duplicates().assign(
            own_team="t", comp="vyse", patch="11.0"))

    monkeypatch.setattr(utility, "_context", context)
    monkeypatch.setattr(utility, "player_names", lambda: {"p": "Player One"})
    monkeypatch.setattr(utility, "_vod", lambda rounds: [])
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y, toward=False:
                        "A Site, toward A Hut" if toward else ("A Site" if x < 1020 else "A Hut"))


def test_thrown_placeable_aim_uses_circular_mean_and_draws_arrow(monkeypatch):
    _patch_spot_data(monkeypatch)
    casts, rounds = _spot_inputs([359, 1, 0])

    spot = utility.spots(casts, rounds)[0]
    report = _report([scout.Item(1, spot, "own")])
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x / 100, y / 100))

    assert set(utility.THROWN_PLACED) == {"razorvine", "nanoswarm", "cyber-cage", "barrier-mesh", "spycam", "chokehold"}
    assert spot.aim is not None and min(spot.aim, 360 - spot.aim) < 1
    assert spot.aim_spread < utility.THROWN_MAX_SPREAD
    assert spot.toward == "A Hut"
    assert "thrown from A Site toward A Hut" in scout._spot_place_text(spot)
    assert 'class="aimline"' in scout._markers(report)
    assert 'class="aimhead"' in scout._markers(report)


def test_thrown_placeable_with_wide_aim_spread_has_no_direction(monkeypatch):
    _patch_spot_data(monkeypatch)
    casts, rounds = _spot_inputs([0, 120, 240])

    spot = utility.spots(casts, rounds)[0]

    assert spot.aim is None
    assert spot.aim_spread > utility.THROWN_MAX_SPREAD
    assert spot.toward == ""
    assert scout._spot_place_text(spot) == (
        "thrown from A Site, a spot other teams rarely throw it from; where it lands varies")


def test_thrown_counter_names_the_cast_spot_and_direction():
    spot = _spot(aim=0, spread=0, toward="A Hut")

    idea = scout._counter(spot, "defender")

    assert idea.startswith("Expect a Razorvine thrown from A Site toward A Hut, set before the round starts.")
    assert "at A Site" not in idea
    assert idea.endswith("(3 of 10 rounds with Vyse).")


def test_thin_sample_is_visible_on_setup_rows_and_in_facts():
    report = _report([scout.Item(1, _spot(series=2), "own")])

    row = scout._rows(report)
    fact_lines = [line for line in scout.facts(report)["lines"] if line.startswith("[1]")]
    line = fact_lines[0]

    assert 'thin: 2 series' in row
    assert 'title="thin: 2 series"' in row
    assert "thin: 2 series" in line


def test_thin_sample_is_visible_for_lineups_and_operator_angles(monkeypatch):
    lineup = utility.Lineup(
        agent="jett", ability="cloudburst", x=100, y=100, angle=0, rounds=4, of_rounds=10,
        t_med=8, callout="A Main", toward="A Site", players=["Player One"], series=2,
        points=np.zeros((1, 2)),
    )
    angle = utility.OpAngle(frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
                            players=["Holder"], x=100, y=0, vx=900, vy=0)
    profile = utility.OpProfile(
        holders=[{"name": "Holder", "agents": ["jett"], "op_rounds": 2, "rounds": 10,
                  "kills": 0, "opening": 0, "t_med": float("nan")}],
        spots=[], league_share=0.5, rounds=10, angles=[angle],
    )
    report = _report(lineups=[lineup], op=profile)
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout, "_site_letters", lambda *args: "")
    monkeypatch.setattr(scout, "_callout_labels", lambda *args: "")
    monkeypatch.setattr(scout, "_op_positions", lambda *args: np.empty((0, 2)))

    lineup_row = scout._lineup_rows(report)
    operator = scout._operator(report, "floor.png", (0, 0, 100, 100))
    facts = "\n".join(scout.facts(report)["lines"])

    assert 'thin: 2 series' in lineup_row
    assert 'title="thin: 2 rounds"' in operator
    assert 'thin: 2 rounds' in operator
    assert "thin: 2 series" in facts
    assert "thin: 2 rounds" in facts


def test_headline_prefers_established_own_setup_and_mentions_standard_usage():
    own = scout.Item(1, _spot(rounds=30, of_rounds=71, series=3), "own", league_rate=0.11)
    standard_spot = _spot(agent="viper", ability="toxic-screen", rounds=71, of_rounds=71, series=4)
    standard = scout.Item(2, standard_spot, "standard", league_rate=0.98)

    lead, note = scout._lead("Cloud9 GC", "lotus", [own, standard])

    assert lead.startswith("Their own: expect Vyse's Razorvine thrown from A Site toward A Hut:")
    assert "30 of 71 defense rounds with Vyse on Lotus (league here 11%)" in lead
    assert note.startswith("Other teams rarely set it there")
    assert "Their most used set-up is a league standard" in note
    assert "Viper's Toxic Screen" in note and "71 of 71 rounds, league here 98%" in note


def test_headline_falls_back_and_names_a_thin_own_setup_when_none_is_established():
    own = scout.Item(1, _spot(rounds=5, of_rounds=10, series=2), "own", league_rate=0.05)
    standard_spot = _spot(agent="viper", ability="toxic-screen", rounds=9, of_rounds=10, series=4)
    standard = scout.Item(2, standard_spot, "standard", league_rate=0.70)

    lead, note = scout._lead("Cloud9 GC", "lotus", [own, standard])

    assert lead.startswith("Expect Viper's Toxic Screen")
    assert note.startswith("Viper's Toxic Screen is a league standard.")
    assert "Their strongest own set-up" in note
    assert "2 series, thin evidence" in note


def test_standard_rule_is_explicit_in_key_tooltip_and_facts_wording():
    for wording in (scout.TAG_HELP["standard"], scout.TAG_WORDS["standard"], scout._key()):
        assert "within 6 m" in wording
        assert "20% or more of league rounds" in wording


def test_buy_type_boundaries_and_first_rounds_of_halves():
    classify = utility.buy_type

    assert classify(1, 10000) == "pistol"
    assert classify(13, 10000) == "pistol"
    assert classify(25, 5600) == "full"  # overtime: every player gets the same credits
    assert classify(27, 1500) == "eco"
    assert classify(2, 1999) == "eco"
    assert classify(2, 2000) == "force"
    assert classify(2, 3899) == "force"
    assert classify(2, 3900) == "full"


def test_buy_filter_lists_all_types_and_carries_row_context():
    spot = _spot(series=3)
    spot.by_buy = {"full": [10, 20], "force": [2, 5], "eco": [1, 3], "pistol": [2, 4]}
    spot.by_context = {f"11.0|{kind}": counts for kind, counts in spot.by_buy.items()}
    report = _report([scout.Item(1, spot, "own")])
    lineup = utility.Lineup(
        agent="jett", ability="cloudburst", x=100, y=100, angle=0, rounds=3, of_rounds=10,
        t_med=8, callout="A Main", toward="A Site", players=["Player One"], series=3,
        points=np.zeros((1, 2)), by_buy=spot.by_buy, by_context=spot.by_context,
    )
    report.lineups = [lineup]

    filters = scout._filters(report)
    setup_row = scout._rows(report)
    lineup_row = scout._lineup_rows(report)

    assert 'data-f="buy"' in filters
    assert '<option value="">All</option>' in filters
    assert '<option value="full">Full buy</option>' in filters
    assert '<option value="force">Force</option>' in filters
    assert '<option value="eco">Eco</option>' in filters
    assert '<option value="pistol">Pistol</option>' in filters
    assert 'data-buy="{&quot;full&quot;:[10,20]' in setup_row
    assert 'data-buy="{&quot;full&quot;:[10,20]' in lineup_row


def test_team_round_buy_distribution_counts_each_team_round_once():
    rows = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "side": "defender",
         "buy": buy, "won": n % 2 == 0, "player_id": f"p{n}"}
        for n, buy in enumerate(("pistol", "eco", "force", "full"), 1)
    ] + [{"series_id": "s", "game_id": "g", "round": 4, "team_id": "t", "side": "defender",
          "buy": "full", "won": True, "player_id": "second-player"}])

    counts = scout._buy_counts(rows, "lotus")
    text = scout._buy_distribution_text(counts)

    assert counts == {"full": 1, "force": 1, "eco": 1, "pistol": 1, "unknown": 0}
    assert "Buy type across 4 team-rounds" in text
    assert "Pistol 1/4 (25%)" in text
    assert "Full buy 1/4 (25%)" in text


def test_spot_records_buy_context_and_round_outcomes(monkeypatch):
    _patch_spot_data(monkeypatch)
    casts, rounds = _spot_inputs([0, 0, 0])

    spot = utility.spots(casts, rounds)[0]

    assert spot.by_buy == {"full": [3, 3]}
    assert spot.by_context == {"11.0|full": [3, 3]}
    assert spot.outcome["11.0|full"] == [2, 3, 0, 0]


def test_outcome_text_requires_eight_rounds_both_with_and_without():
    assert scout._outcome_text((18, 30, 14, 41)) == "won 18 of 30 with it (60%) · 14 of 41 without (34%)"
    assert scout._outcome_text((3, 7, 8, 15)) == "too few rounds with it to compare"
    assert scout._outcome_text((3, 10, 5, 7)) == "too few rounds without it to compare"
    assert scout._outcome_text((3, 10, 5, 0)) == "used in every round: nothing to compare"


def test_counter_ideas_do_not_repeat_round_win_rates():
    spot = _spot(rounds=10, of_rounds=25, outcome={"11.0|full": [3, 10, 8, 15]})

    assert "won" not in scout._counter(spot, "defender").casefold()


def test_outcome_rows_show_counts_and_share_context_data():
    outcome = {"11.0|full": [18, 30, 14, 41]}
    report = _report([scout.Item(1, _spot(rounds=30, of_rounds=71, outcome=outcome), "own")])

    row = scout._rows(report)
    fact_lines = [line for line in scout.facts(report)["lines"] if line.startswith("[1]")]
    line = fact_lines[0]

    assert "won 18 of 30 with it (60%) · 14 of 41 without (34%)" in row
    assert "Outcome:" not in line
    assert "Outcome: won 18 of 30" in fact_lines[1]
    assert "won" not in line[line.index("Counter idea"):].casefold()
    assert "Rounds without it include rounds where the player set up elsewhere." in "\n".join(scout.facts(report)["lines"])
    assert 'data-out="{&quot;11.0|full&quot;:[18,30,14,41]}' in row
    assert "Rounds won with and without it: a correlation, not a cause." in scout._key()


def test_formation_zone_string_order_and_rotating_players():
    assert utility.zone("A Main") == "A"
    assert utility.zone("Mid Top") == "Mid"
    assert utility.zone("Attacker Side Spawn") == "other"
    assert utility.formation_string(["Mid", "A", "A", "other", "B"]) == "A2 B1 Mid1 rotating1"


def test_formation_summary_top_four_share_and_stacked_rounds():
    rounds = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "won": n in (1, 3)}
        for n in range(1, 6)
    ])
    shapes = [
        ["A", "A", "A", "B", "Mid"],
        ["B", "B", "C", "Mid", "other"],
        ["A", "A", "B", "C", "Mid"],
        ["C", "C", "Mid", "other", "other"],
        ["B", "Mid", "Mid", "other", "other"],
    ]
    samples = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "player_id": f"p{i}", "zone": z}
        for n, zones in enumerate(shapes, 1) for i, z in enumerate(zones)
    ])

    result = utility.formations(samples, rounds, "lotus")

    assert result["total"] == 5
    assert len(result["top"]) == utility.FORMATION_TOP
    assert result["top"][0] == {"formation": "A2 B1 C1 Mid1", "rounds": 1, "share": 0.2, "won": 1}
    assert result["stacked"] == {"rounds": 1, "won": 1, "total": 5, "by_site": {"A": 1}}


def test_site_hits_map_plant_zones_time_and_no_plant_win_rate(monkeypatch):
    rounds = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "won": n in (1, 3, 5)}
        for n in range(1, 6)
    ])
    plants = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "team_id": "t", "t": 75, "x": 100, "y": 0},
        {"series_id": "s", "game_id": "g", "round": 2, "team_id": "t", "t": 90, "x": 900, "y": 0},
        {"series_id": "s", "game_id": "g", "round": 3, "team_id": "t", "t": 105, "x": 100, "y": 0},
    ])
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y: "A Site" if x < 500 else "B Site")

    result = utility.site_hits(plants, rounds, "lotus")

    assert result["total"] == 5
    assert [{key: value for key, value in site.items() if key != "by_buy"} for site in result["sites"]] == [
        {"zone": "A", "plants": 2, "share": 0.4, "t_med": 90.0, "won": 2},
        {"zone": "B", "plants": 1, "share": 0.2, "t_med": 90.0, "won": 0},
    ]
    assert {key: value for key, value in result["without"].items() if key != "by_buy"} == {
        "rounds": 2, "won": 1, "share": 0.4}


def test_tactical_sections_and_assistant_facts_are_sample_counted(monkeypatch):
    report = _report()
    report.formation = {
        "total": 5, "top": [{"formation": "A2 B2 Mid1", "rounds": 2, "share": 0.4, "won": 1}],
        "stacked": {"rounds": 1, "won": 1, "total": 5},
    }
    report.site_hits = {
        "total": 5,
        "sites": [{"zone": "A", "plants": 2, "share": 0.4, "t_med": 75, "won": 1}],
        "without": {"rounds": 1, "won": 0, "share": 0.2},
    }
    formation_html = scout._formation_section(report)
    hit_html = scout._site_hits_section(report)
    facts = "\n".join(scout.facts(report)["lines"])

    assert "Where the five stand at 0:10" in formation_html
    assert "2 of 5 rounds (40%) · won 1 of 2" in formation_html
    assert "Stacked: 3+ defenders on one site in 1 of 5 (20%)" in formation_html
    assert "Where they hit" in hit_html and "Counts all buy types" not in hit_html
    assert 'data-sitebuy="{}"' in hit_html
    assert "Median 1:15 after the buy phase across 2 plants" in hit_html
    assert "[F1] Formation at 0:10 A2 B2 Mid1: 2 of 5 defense rounds (40%); won 1 of 2." in facts
    assert "[F5] Stacked at 0:10: 3+ defenders on one site in 1 of 5 (20%)" in facts
    assert "[H1] A plant: 2 of 5 attack rounds (40%); median 1:15 after the buy phase across 2 plants" in facts
    assert "[H0] No plant: 1 of 5 attack rounds (20%); won 0 of 1 (0%)." in facts


def test_roster_report_formation_placeholder_is_clear():
    report = _report()
    report.kicker = "New roster scouting"

    section = scout._formation_section(report)

    assert "Formations need matches together: shown once the roster has played." in section


def test_site_guard_accepts_rendered_attack_tactics_with_sample_sizes(tmp_path, monkeypatch):
    report = _report()
    report.side = "attacker"
    report.formation = {
        "total": 5, "top": [{"formation": "A2 B2 Mid1", "rounds": 2, "share": 0.4, "won": 1}],
        "stacked": {"rounds": 1, "won": 1, "total": 5},
    }
    report.site_hits = {
        "total": 5,
        "sites": [{"zone": "A", "plants": 2, "share": 0.4, "t_med": 75, "won": 1}],
        "without": {"rounds": 1, "won": 0, "share": 0.2},
    }
    report.lead = "Team X planted A in 2 of 5 attack rounds."
    report.duels = {"players": [{"name": "Player One", "duels": 5, "won_duels": 3, "t_med": 20,
                                 "kill_calls": ["A Main"], "death_calls": ["A Site"],
                                 "kill_round_wins": 2, "kill_rounds": 3, "death_round_wins": 1,
                                 "death_rounds": 2, "kill_bands": {}, "death_bands": {}}],
                    "left_out": 0, "league": {}}
    report.pistol = {"rounds": 1, "won": 1, "plants": {"A": 1}, "formations": {}, "most_sites": {},
                     "after_won": {"rounds": 1, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}}
    monkeypatch.setattr(scout.maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(scout.maps, "callouts", lambda map_name: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: np.zeros((scout.maps.GRID, scout.maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))
    report_dir = tmp_path / "r"
    report_dir.mkdir()
    (report_dir / "attack.html").write_text(scout.render(report), encoding="utf-8")

    assert _check_site().problems(tmp_path) == []

def test_formations_and_site_hits_use_only_the_report_series_and_side(monkeypatch):
    rounds = pd.DataFrame([
        {"series_id": s, "game_id": s + "g", "round": n, "team_id": "t1", "side": side, "won": True}
        for s in ("old", "new") for n in (2, 3) for side in ("defender", "attacker")
    ])
    samples = pd.DataFrame([
        {"series_id": s, "game_id": s + "g", "round": n, "player_id": f"p{k}", "team_id": "t1", "x": 0, "y": 0}
        for s in ("old", "new") for n in (2, 3) for k in range(5)
    ])
    plants = pd.DataFrame([
        {"series_id": s, "game_id": s + "g", "round": 2, "team_id": "t1", "t": 50.0, "x": 0, "y": 0}
        for s in ("old", "new")
    ])
    monkeypatch.setattr(utility, "team_rounds", lambda map_name: rounds)
    monkeypatch.setattr(utility, "defender_samples", lambda map_name, sample_t=utility.FORMATION_T: samples)
    monkeypatch.setattr(utility, "plant_actions", lambda map_name: plants)
    monkeypatch.setattr(utility.maps, "callout", lambda map_name, x, y, **kw: "A Site")

    formation, hits = scout._team_tactical_sections("lotus", "t1", "defender", {"new"})
    assert hits is None
    assert formation["total"] == 2 and formation["top"][0]["rounds"] == 2

    formation, hits = scout._team_tactical_sections("lotus", "t1", "attacker", {"new"})
    assert formation is None
    assert hits["total"] == 2 and hits["sites"][0]["plants"] == 1
