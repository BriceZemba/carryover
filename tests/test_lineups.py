import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carryover import maps, scout, utility


def _lineup(ability="cloudburst", *, agent="jett", x=1000, y=1000, angle=0, rounds=3, of_rounds=10,
            callout="A Main", toward="A Site", players=None, points=None):
    return utility.Lineup(
        agent=agent, ability=ability, x=x, y=y, angle=angle, rounds=rounds, of_rounds=of_rounds,
        t_med=8, callout=callout, toward=toward, players=players or ["Player One"], series=2,
        vod=[{"date": "2026-09-01", "map_no": 1, "vs": "Team X", "rounds": [1, 3]}],
        points=np.asarray(points if points is not None else [[x, y]], dtype=float),
    )


def _site_checker():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_lineups", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_thrown_allowlist_and_family_legend_are_complete():
    expected = {
        "omen": ("dark-cover", "paranoia"),
        "viper": ("poison-cloud", "snake-bite"),
        "jett": ("cloudburst",),
        "breach": ("flashpoint", "fault-line", "aftershock"),
        "sova": ("recon-bolt", "shock-bolt"),
        "fade": ("haunt", "seize"),
        "kay/o": ("flash-drive", "frag-ment", "zero-point"),
        "skye": ("guiding-light",),
        "phoenix": ("curveball", "hot-hands"),
        "yoru": ("blindside",),
        "brimstone": ("incendiary",),
        "raze": ("paint-shells", "boom-bot"),
        "gekko": ("dizzy",),
    }
    abilities = {ability for abilities in expected.values() for ability in abilities}

    assert utility.THROWN == expected
    assert set(utility.THROWN_FAMILY) == abilities
    assert set(utility.THROWN_FAMILY.values()) == set(utility.LINEUP_FAMILIES)
    assert not abilities.intersection({"sky-smoke", "stars", "nebula", "owl-drone", "prowler", "trailblazer",
                                       "high-gear", "shrouded-step", "gatecrash"})


def test_lineups_cluster_position_and_direction_and_ignore_out_of_window_casts(monkeypatch):
    rows = []
    for round_number, x, angle, t in [
        (1, 1000, 0, -40), (2, 1010, 0, 0), (3, 990, 0, 25),
        (4, 1050, 10, -40), (5, 1040, 10, 0), (6, 1060, 10, 25),
        (7, 1000, 45, 0), (8, 1010, 45, 5), (9, 990, 45, 10),
        (10, 5000, 0, 0), (11, 5010, 0, 5), (12, 4990, 0, 10),
        (13, 1000, 0, 26),
    ]:
        radians = math.radians(angle)
        rows.append({"series_id": "s", "game_id": "g", "round": round_number, "player_id": "p",
                     "agent": "omen", "ability": "dark-cover", "x": x, "y": 1000,
                     "view_x": math.cos(radians), "view_y": math.sin(radians), "t": t})
    casts = pd.DataFrame(rows)
    casts.attrs.update(map="synthetic", side="defender")
    rounds = casts[["series_id", "game_id", "round", "player_id", "agent"]].copy()
    monkeypatch.setattr(utility, "player_names", lambda: {"p": "Player One"})
    monkeypatch.setattr(utility, "_vod", lambda used: [])
    monkeypatch.setattr(maps, "callout", lambda *args, **kwargs: "C Site")

    result = utility.lineups(casts, rounds)

    assert len(result) == 3
    assert sorted(ln.rounds for ln in result) == [3, 3, 6]
    combined = next(ln for ln in result if ln.rounds == 6)
    assert combined.x == pytest.approx(1025)
    assert combined.angle == pytest.approx(5)
    assert all(ln.of_rounds == 13 for ln in result)
    assert all(ln.toward == "" for ln in result)


def test_aim_toward_uses_first_callout_entered_on_the_ray(monkeypatch):
    def callout(map_name, x, y, **kwargs):
        return "Start" if x < 1100 else "First" if x < 1400 else "Later"

    monkeypatch.setattr(maps, "callout", callout)

    assert utility.aim_toward("synthetic", 1000, 2000, 0) == "First"
    assert utility.angle_diff(350, 10) == pytest.approx(20)


def test_lineup_round_threshold_counts_distinct_rounds(monkeypatch):
    casts = pd.DataFrame([
        {"series_id": "s", "game_id": "g", "round": 1, "player_id": "p", "agent": "jett",
         "ability": "cloudburst", "x": x, "y": 1000, "view_x": 1, "view_y": 0, "t": 5}
        for x in (1000, 1005, 1010)
    ])
    casts.attrs.update(map="synthetic", side="defender")
    rounds = casts[["series_id", "game_id", "round", "player_id", "agent"]].drop_duplicates()
    monkeypatch.setattr(utility, "player_names", lambda: {"p": "Player One"})
    monkeypatch.setattr(utility, "_vod", lambda used: [])

    assert utility.lineups(casts, rounds, min_rounds=2) == []


def test_lineup_time_preserves_pre_round_median():
    assert scout._lineup_time(-8) == "8 s before the round starts"
    assert scout._lineup_time(8) == "8 s into the round"


def test_shown_lineups_enforces_quarter_share_and_eight_item_cap():
    candidates = [_lineup(x=i, rounds=round(share * 100), of_rounds=100)
                  for i, share in enumerate((.60, .55, .50, .45, .40, .35, .30, .25, .25, .24))]

    result = utility.shown_lineups(candidates)

    assert len(result) == utility.LINEUP_MAX == 8
    assert [ln.share for ln in result] == sorted((ln.share for ln in result), reverse=True)
    assert result[-1].share == .25
    assert all(ln.share >= utility.LINEUP_MIN_SHARE for ln in result)


def test_lineup_section_is_aggregate_and_has_vod_facts_and_printable_map(monkeypatch):
    lineup = _lineup(points=[[9876, 5432], [9880, 5435], [9883, 5431]])
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Ascent report", map_name="synthetic",
        items=[], agents=[], kpis=[("33 of 71", "Defense rounds won", "46%; league defense here 48%")],
        lead="", lead_note="", lineups=[lineup],
        formation={"total": 71, "top": [{"formation": "A1 B2 C2", "rounds": 10, "share": 10 / 71, "won": 5}],
                   "stacked": {"rounds": 20, "won": 10, "total": 71},
                   "rotations": {"rounds": 18, "total": 71, "moves": [{"from": "A", "to": "B", "count": 5}]}},
        ultimates={"rows": [{"player": "Player One", "agent": "jett", "ability": "blade storm",
                              "rounds": 5, "of_rounds": 71, "share": 5 / 71, "t_med": 40,
                              "zones": {"A": 3, "B": 2}, "after_plant": 1}], "missing": []},
    )
    monkeypatch.setattr(maps, "floor_png", lambda *args, **kwargs: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(maps, "callouts", lambda map_name: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: np.zeros((maps.GRID, maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))

    page = scout.render(report)
    group = re.search(r'<g class="lineup fam\d" data-ln="1">(.*?)</g>', page, re.S)
    assert group is not None
    assert group.group(1).count("<circle ") == 1
    assert group.group(1).count("<line ") == 1
    assert "Lineups: the throws they repeat" in page
    assert ("GRID records where a throw starts and where the player looks, not where it lands: "
            "each arrow shows the spot and the direction, not the landing point.") in page
    assert "Smoke or wall" in page and "Full screen" in page
    assert "land" not in scout._lineup_rows(report).lower()
    assert "9876" not in page and "5432" not in page
    assert "Rounds to check on VOD" in page
    facts = scout.facts(report)
    lineup_fact = next(line for line in facts["lines"] if line.startswith("[L1]"))
    assert "from A Main, toward A Site" in lineup_fact
    assert "2 series" in lineup_fact and "Rounds to check on VOD" in lineup_fact
    assert all(not re.search(r"\b[xy]\s*[=:]\s*-?\d", line) for line in facts["lines"])


def test_site_guard_accepts_aggregate_lineup_and_refuses_extra_centres_and_coordinates(tmp_path, monkeypatch):
    lineup = _lineup()
    report = scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Ascent report", map_name="synthetic",
        items=[], agents=[], kpis=[("33 of 71", "Defense rounds won", "46%; league defense here 48%")],
        lead="", lead_note="", lineups=[lineup],
        formation={"total": 71, "top": [{"formation": "A1 B2 C2", "rounds": 10, "share": 10 / 71, "won": 5}],
                   "stacked": {"rounds": 20, "won": 10, "total": 71},
                   "rotations": {"rounds": 18, "total": 71, "moves": [{"from": "A", "to": "B", "count": 5}]}},
        ultimates={"rows": [{"player": "Player One", "agent": "jett", "ability": "blade storm",
                              "rounds": 5, "of_rounds": 71, "share": 5 / 71, "t_med": 40,
                              "zones": {"A": 3, "B": 2}, "after_plant": 1}], "missing": []},
    )
    monkeypatch.setattr(maps, "floor_png", lambda *args, **kwargs: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(maps, "callouts", lambda map_name: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: np.zeros((maps.GRID, maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))
    page = scout.render(report)
    report_dir = tmp_path / "r"
    report_dir.mkdir()
    html_path = report_dir / "lineup.html"
    html_path.write_text(page, encoding="utf-8")
    checker = _site_checker()

    assert checker.problems(tmp_path) == []

    html_path.write_text(page.replace('<circle class="lineupdot"', '<circle class="extra"/><circle class="lineupdot"'),
                         encoding="utf-8")
    assert any("lineup 1 has 2 centres" in problem for problem in checker.problems(tmp_path))
    facts_path = report_dir / "lineup.json"
    facts_path.write_text(json.dumps({"title": "Report", "lines": ["Cast at x=12"]}), encoding="utf-8")
    assert any("assistant file holds coordinates" in problem for problem in checker.problems(tmp_path))