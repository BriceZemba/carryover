import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carryover import calltest, scout, utility


def _outcomes(plants, team="t", series="s", dates=None):
    """Hand-made team attack rounds: one plant zone (or "no plant") per round, plant at 40 s when planted."""
    rows = []
    for n, plant in enumerate(plants, 1):
        rows.append({"series_id": series if dates is None else dates[n - 1][0], "game_id": "g", "round": n,
                     "team_id": team, "won": plant != "no plant", "plant": plant,
                     "plant_t": np.nan if plant == "no plant" else 40.0,
                     **({"date": dates[n - 1][1]} if dates else {})})
    return pd.DataFrame(rows)


def _position_signals(rounds, zone="C", count=4, t=20, team="t", series="s"):
    return pd.DataFrame([{"series_id": series, "game_id": "g", "round": n, "team_id": team, "kind": "position",
                          "zone": zone, "count": count, "t": t, "agent": "", "ability": "",
                          "signal": f"position|{count}|{zone}|{t}"} for n in rounds])


def _samples(round_zones, t=20, team="t"):
    """Attacker samples at time t: round -> list of zones (one per player)."""
    return pd.DataFrame([{"series_id": "s", "game_id": "g", "round": n, "team_id": team, "player_id": f"p{i}",
                          "t": t, "zone": zone} for n, zones in round_zones.items() for i, zone in enumerate(zones)])


def test_round_outcomes_keep_no_plant_rounds_in_the_denominator(monkeypatch):
    monkeypatch.setattr(utility.maps, "callout", lambda _map, x, y, **kw: "C Site" if x > 0 else "A Site")
    rounds = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": n, "team_id": "t", "side": "attacker",
                            "won": n < 3} for n in (1, 2, 3)])
    plants = pd.DataFrame([{"series_id": "s", "game_id": "g", "round": 1, "team_id": "t", "t": 50, "x": 100, "y": 0},
                           {"series_id": "s", "game_id": "g", "round": 2, "team_id": "t", "t": 45, "x": -100, "y": 0}])

    outcomes = utility.round_outcomes(rounds, plants, "lotus")
    signals = _position_signals([1, 2, 3])

    assert outcomes.plant.tolist() == ["C", "A", "no plant"]
    counts = utility.signal_counts(outcomes, signals)["position|4|C|20"]
    assert counts["rounds"] == 3 and counts["plants"] == {"C": 1, "A": 1, "no plant": 1}


def test_position_signal_counts_zones_and_leaves_out_late_samples():
    outcomes = _outcomes(["C", "C", "no plant"])
    outcomes.loc[1, "plant_t"] = 22.0  # the 0:20 sample is only 2 s before this plant
    samples = {20: _samples({1: ["C", "C", "C", "C", "A"], 2: ["C", "C", "C", "C", "B"], 3: ["C", "C", "C", "Mid", "A"]})}

    signals = utility.signal_rounds(outcomes, samples, pd.DataFrame(), "lotus")
    found = set(zip(signals["round"].astype(int), signals.signal))

    assert (1, "position|4|C|20") in found and (1, "position|3|C|20") in found
    assert not any(n == 2 for n, _ in found)  # late sample left out
    assert (3, "position|3|C|20") in found and (3, "position|4|C|20") not in found
    assert not any("Mid" in name for _, name in found)  # Mid is not a site


def test_utility_signal_window_and_one_count_per_round():
    outcomes = _outcomes(["C", "C", "C", "no plant"])
    outcomes.loc[2, "plant_t"] = 15.0
    casts = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "team_id": "t", "agent": "fade", "ability": "prowler", "t": 5, "zone": "C"},
        {"series_id": "s", "game_id": "g", "round": 1, "team_id": "t", "agent": "fade", "ability": "prowler", "t": 9, "zone": "C"},
        {"series_id": "s", "game_id": "g", "round": 2, "team_id": "t", "agent": "fade", "ability": "prowler", "t": 26, "zone": "C"},
        {"series_id": "s", "game_id": "g", "round": 2, "team_id": "t", "agent": "fade", "ability": "prowler", "t": -3, "zone": "C"},
        {"series_id": "s", "game_id": "g", "round": 3, "team_id": "t", "agent": "fade", "ability": "prowler", "t": 8, "zone": "C"},
        {"series_id": "s", "game_id": "g", "round": 4, "team_id": "t", "agent": "fade", "ability": "prowler", "t": 20, "zone": "C"},
    ])

    signals = utility.signal_rounds(outcomes, {}, casts, "lotus")

    # round 1 counts once; round 2 is after 25 s or in the buy phase; round 3 is 7 s before its plant
    assert sorted(signals["round"].astype(int).tolist()) == [1, 4]
    assert set(signals.signal) == {"utility|fade|prowler|C"}


def test_call_needs_eight_rounds_half_the_rounds_and_fifteen_points():
    # 20 rounds: C planted in 9 (45%). Signal X: 8 rounds, C in 5 (62.5%, +17.5 points) -> a call.
    plants = ["C"] * 5 + ["no plant"] * 3 + ["C"] * 4 + ["A"] * 8
    outcomes = _outcomes(plants)
    signals = _position_signals(range(1, 9))
    calls = utility.site_calls(outcomes, signals, pd.DataFrame(), pd.DataFrame())
    assert [c["signal"] for c in calls["calls"]] == ["position|4|C|20"]
    assert calls["calls"][0]["plants"] == {"C": 5, "no plant": 3}

    seven = _position_signals(range(1, 8))  # 7 rounds: under the minimum
    assert utility.site_calls(outcomes, seven, pd.DataFrame(), pd.DataFrame())["calls"] == []

    lift = _outcomes(["C"] * 5 + ["no plant"] * 3 + ["C"] * 7 + ["A"] * 5)  # base 60%: +2.5 points only
    assert utility.site_calls(lift, signals, pd.DataFrame(), pd.DataFrame())["calls"] == []

    half = _outcomes(["C"] * 3 + ["no plant"] * 5 + ["A"] * 12)  # 3 of 8 under 50%
    result = utility.site_calls(half, signals, pd.DataFrame(), pd.DataFrame())
    assert result["calls"] == []
    assert result["against"]["signal"] == "position|4|C|20" and result["against"]["k"] == 3


def test_expected_share_uses_the_league_share_for_the_same_signal_as_twenty_rounds():
    outcomes = _outcomes(["C"] * 12 + ["no plant"] * 2 + ["A"] * 20 + ["no plant"] * 6 + ["C"] * 4)
    signals = _position_signals(range(1, 15))
    league = _outcomes(["C"] * 6 + ["A"] * 4, team="u")
    league_signals = _position_signals(range(1, 11), team="u")

    call = utility.site_calls(outcomes, signals, league, league_signals)["calls"][0]

    assert (call["k"], call["rounds"]) == (12, 14)
    assert call["league"] == {"k": 6, "n": 10, "share": 0.6, "same_signal": True}
    assert abs(call["expected"] - (12 + 20 * 0.6) / (14 + 20)) < 1e-12


def test_best_call_per_site_and_kind_and_sites_without_a_call():
    outcomes = _outcomes(["C"] * 10 + ["A"] * 5 + ["B"] * 5)
    signals = pd.concat([_position_signals(range(1, 11), t=20), _position_signals(range(1, 9), t=30)])
    result = utility.site_calls(outcomes, signals, pd.DataFrame(), pd.DataFrame())

    assert [c["signal"] for c in result["calls"]] == ["position|4|C|20"]
    assert result["no_call"] == [{"zone": "A", "plants": 5}, {"zone": "B", "plants": 5}]


def test_plant_compare_points_to_points_away_or_no_clear_tell():
    to = utility.plant_compare({"C": 24, "A": 6}, {"C": 12, "A": 30, "no plant": 4})
    away = utility.plant_compare({"C": 4, "A": 10, "no plant": 6}, {"C": 32, "A": 20, "no plant": 4})
    assert scout._tell_text({"C": 24, "A": 6}, {"C": 12, "A": 30, "no plant": 4}) == \
        "points to C: planted there in 24 of 30 with it, 12 of 46 without"
    assert to["zone"] == "C" and to["direction"] == "to"
    assert scout._tell_text({"C": 4, "A": 10, "no plant": 6}, {"C": 32, "A": 20, "no plant": 4}) == \
        "points away from C: 4 of 20 with it, 32 of 56 without"
    assert away["direction"] == "away"
    assert scout._tell_text({"C": 6, "A": 4}, {"C": 5, "A": 5}) == "no clear tell"  # 10 points only
    assert scout._tell_text({"C": 7}, {"A": 30}) == "no clear tell"  # 7 rounds with it: too few


def test_plants_without_counts_the_agent_rounds_without_it_even_with_a_repeated_key():
    rounds = _outcomes(["C", "C", "A", "no plant"]).assign(agent="viper")
    used = rounds.iloc[:2]

    # lineups pass the team key twice when the casts already carry it
    without = utility._plants_without(rounds, rounds, used, ["series_id", "game_id", "round", "team_id", "team_id"])

    assert without == {"A": 1, "no plant": 1}


def _call(**changes):
    call = {"signal": "position|4|C|20", "kind": "position", "zone": "C", "count": 4, "t": 20, "agent": "",
            "ability": "", "rounds": 14, "plants": {"C": 12, "no plant": 2}, "k": 12, "share": 12 / 14,
            "base_k": 36, "base_share": 36 / 76, "league": {"k": 769, "n": 1300, "share": 0.6, "same_signal": True},
            "expected": 0.71}
    call.update(changes)
    return call


def test_call_and_counter_example_wording():
    assert scout._call_text(_call(), 76) == (
        "4+ attackers at C at 0:20: C plant in 12 of 14 rounds (86%), no plant in 2; league 60% (769 of 1300); "
        "all their rounds 47% (36 of 76). Expect about 71% in a new match.")
    cast = _call(kind="utility", agent="fade", ability="prowler", plants={"C": 9, "A": 1}, rounds=10, k=9)
    assert scout._call_text(cast, 76).startswith("Fade's Prowler from C in the first 25 s: C plant in 9 of 10 rounds "
                                                 "(90%), A in 1;")
    against = {"kind": "position", "zone": "A", "count": 4, "t": 10, "rounds": 18, "k": 8,
               "plants": {"A": 8, "C": 5, "no plant": 5}}
    assert scout._against_text(against) == ("4+ at A at 0:10: A plant in 8 of 18 rounds (44%), no plant in 5. "
                       "Seen often, but too weak to call the site.")


def _report(**changes):
    report = scout.Report(kicker="Opponent scouting", title="Team X", subtitle="Lotus attack", map_name="lotus",
                          items=[], agents=[], kpis=[], lead="", lead_note="", side="attacker",
                          site_calls={"total": 76, "calls": [_call()], "no_call": [{"zone": "B", "plants": 5}],
                                      "against": {"kind": "position", "zone": "A", "count": 4, "t": 10,
                                                  "rounds": 18, "k": 8, "plants": {"A": 8, "C": 5, "no plant": 5}},
                                      "shapes": {"total": 76, "top": [{"formation": "A2 C3", "rounds": 12,
                                                                        "share": 12 / 76, "won": 7,
                                                                        "plants": {"C": 8, "A": 2, "no plant": 2}}]}})
    for key, value in changes.items():
        setattr(report, key, value)
    return report


def test_section_rows_bars_and_facts_share_the_wording():
    report = _report()
    html = scout._site_calls_section(report)
    lines = scout._site_call_facts(report)

    assert '<h2 id="sitecalls">What follows: signals and the site</h2>' in html
    assert 'data-tag="C1"' in html and "Expect about 71% in a new match." in html
    assert html.count('class="callbar"') == 3  # one call, one counter-example, one shape
    assert 'class="site-c" style="width:85.7%"' in html and 'class="site-none" style="width:14.3%"' in html
    assert 'class="calltick" style="left:60.0%"' in html
    assert "No signal points to B: 5 plants." in html
    assert ("4+ at A at 0:10: A plant in 8 of 18 rounds (44%), no plant in 5. "
                       "Seen often, but too weak to call the site.") in html
    assert "A2 C3: 12 of 76 attack rounds (16%) · then C 8, A 2, no plant 2 · won 7 of 12" in html
    assert "[C1] " + scout._call_text(_call(), 76) in lines
    assert "[S1] Attack shape at 0:20 A2 C3: 12 of 76 attack rounds (16%) · then C 8, A 2, no plant 2 · won 7 of 12." in lines
    assert not any("caus" in line.replace("not causes", "") for line in lines)


def test_section_only_on_team_attack_reports():
    assert scout._site_calls_section(_report(side="defender")) == ""
    assert scout._site_calls_section(_report(kicker="New roster scouting")) == ""
    assert scout._site_call_facts(_report(kicker="New roster scouting")) == []
    assert "No attack rounds in this report." in scout._site_calls_section(_report(site_calls=None))


def test_attack_shapes_count_what_was_planted_after_each():
    samples = _samples({1: ["A", "A", "C", "C", "C"], 2: ["A", "A", "C", "C", "C"], 3: ["B"] * 5})
    rounds = _outcomes(["C", "no plant", "B"])[["series_id", "game_id", "round", "team_id", "won", "plant"]]

    shapes = utility.formations(samples, rounds, "lotus")

    assert shapes["top"][0] == {"formation": "A2 C3", "rounds": 2, "share": 2 / 3, "won": 1,
                                "plants": {"C": 1, "no plant": 1}}


def test_calltest_splits_series_by_date_and_counts_calls_on_the_later_half():
    first, second, start = calltest.split_series({"s3": "2026-03-01", "s1": "2026-01-01", "s4": "2026-04-01",
                                                  "s2": "2026-02-01"})
    assert (first, second, start) == (["s1", "s2"], ["s3", "s4"], "2026-03-01")

    dates = [("s1", "2026-01-01")] * 10 + [("s2", "2026-02-01")] * 10 + [("s3", "2026-03-01")] * 10 \
        + [("s4", "2026-04-01")] * 10
    plants = (["C"] * 8 + ["A"] * 2) + (["C"] * 2 + ["A"] * 8) + (["C"] * 5 + ["A"] * 5) + (["A"] * 10)
    outcomes = _outcomes(plants, dates=dates)
    signals = pd.concat([
        pd.DataFrame([{"series_id": s, "game_id": "g", "round": n, "team_id": "t", "kind": "position", "zone": "C",
                       "count": 4, "t": 20, "agent": "", "ability": "", "signal": "position|4|C|20"}])
        for n, (s, _) in enumerate(dates, 1) if plants[n - 1] == "C" or n in (31, 32, 33)])
    league = _outcomes(["C"] * 3 + ["A"], team="u", dates=[("s9", "2026-02-15")] * 2 + [("s8", "2026-05-01")] * 2)
    league_signals = pd.DataFrame([{"series_id": s, "game_id": "g", "round": n, "team_id": "u", "kind": "position",
                                    "zone": "C", "count": 4, "t": 20, "agent": "", "ability": "",
                                    "signal": "position|4|C|20"} for n, s in ((1, "s9"), (2, "s9"), (3, "s8"))])

    rows = calltest.team_map_rows("lotus", "t", pd.concat([outcomes, league]), pd.concat([signals, league_signals]))

    assert len(rows) == 1
    row = rows[0]
    assert row["signal"] == "position|4|C|20" and row["zone"] == "C"
    # first half: 10 signal rounds, all C; league only from s9 (before 2026-03-01): 2 of 2 C
    assert row["share"] == 1.0 and abs(row["expected"] - (10 + 20 * 1.0) / 30) < 1e-12
    # second half: signal in the 5 C rounds of s3 plus 3 A rounds of s4 -> 5 of 8; base C 5 of 20
    assert (row["later_hits"], row["later_rounds"], row["later_base_hits"], row["later_total"]) == (5, 8, 5, 20)
    summary = calltest.summarize(pd.DataFrame(rows))
    assert summary["position"]["share"] == 5 / 8 and summary["position"]["base"] == 0.25
    assert summary["position"]["beat"] == 1 and summary["utility"]["calls"] == 0


def test_trust_figures_come_from_the_calltest_constants(monkeypatch, tmp_path):
    monkeypatch.setattr(scout.config, "CACHE_DIR", tmp_path)  # no backtest file: only the constants are read
    position, cast = scout.site_call_trust()
    d = scout.SITE_CALL_TRUST["position"]
    assert position[0] == f"{d['hits'] / d['rounds']:.0%}" and f"{d['hits']} of {d['rounds']}" in position[2]
    assert "utility calls" in cast[1]
    assert scout.site_call_trust()[0] in scout._trust(False, side="attacker")
    assert scout.site_call_trust()[0] not in scout._trust(True, side="attacker")


def _checker():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_calls", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_guard_refuses_the_old_call_and_incomplete_call_rows(tmp_path):
    checker = _checker()
    folder = tmp_path / "r"
    folder.mkdir()
    page = ('<main data-kind="team" data-side="attacker"><section class="sitecalls"><h2 id="sitecalls">What follows</h2>'
            '<div class="call-list"><div class="call-row" data-tag="C1"><b>[C1]</b><span>4+ attackers at C at 0:20: '
            'C plant in 12 of 14 rounds (86%); league 60% (6 of 10); all their rounds 47% (36 of 76). '
            'Expect about 71% in a new match.</span></div>'
            '<div class="call-row" data-tag="C2"><b>[C2]</b><span>3+ attackers at A at 0:10: A plant in 9 of 12 '
            'rounds (75%); league 50%.</span></div></div></section>'
            '<p>Call the C hit on Fade: it came first in 3 of 5 C plants.</p></main>')
    (folder / "x.html").write_text(page, encoding="utf-8")

    problems = checker.problems(tmp_path)

    assert any("it came first in" in problem for problem in problems)
    assert not any("[C1]" in problem for problem in problems)
    assert any("[C2] lacks the league share" in problem for problem in problems)
    assert any("[C2] lacks the team's base share" in problem for problem in problems)
    assert any("[C2] lacks the expected share" in problem for problem in problems)


def test_site_guard_requires_the_section_on_team_attack_pages_only(tmp_path):
    checker = _checker()
    folder = tmp_path / "r"
    folder.mkdir()
    (folder / "x.html").write_text('<main data-kind="team" data-side="attacker"></main>', encoding="utf-8")
    assert any("site-call section is missing" in p for p in checker.problems(tmp_path))
    (folder / "x.html").write_text('<main data-kind="roster" data-side="attacker"><section class="sitecalls">'
                                   '</section></main>', encoding="utf-8")
    assert any("unexpected site-call section" in p for p in checker.problems(tmp_path))


def test_facts_cite_every_call_row_on_the_page(tmp_path):
    checker = _checker()
    folder = tmp_path / "r"
    folder.mkdir()
    report = _report()
    (folder / "x.html").write_text(scout._site_calls_section(report), encoding="utf-8")
    (folder / "x.json").write_text(json.dumps({"title": "x", "lines": scout._site_call_facts(report)}),
                                   encoding="utf-8")
    assert not any("facts tag" in problem for problem in checker.problems(tmp_path))
