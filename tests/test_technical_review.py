"""Corrections from an outside technical review: casts after a round's end, stale samples, the other-teams control,
player-level intervals, walls compared by aim, and three display details."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from carryover import backtest, cache, evaluate, scout, utility

ROUNDS = [{"game_id": "g", "round": 1, "start_ts": 0.0, "freeze_end_ts": 30.0, "end_ts": 100.0},
          {"game_id": "g", "round": 2, "start_ts": 200.0, "freeze_end_ts": 230.0, "end_ts": 300.0}]


def _cast(second):
    return {"game_id": "g", "occurred_at": second, "player_id": "p", "ability": "turret", "quality": "ok",
            "interpolated": {"position": {"x": 1, "y": 2}, "view": {"x": 1, "y": 0}}}


def test_casts_after_the_end_of_a_round_are_left_out(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl.zst"
    path.write_bytes(b"")
    monkeypatch.setattr(cache.config, "supplement_path", lambda _series: path)
    monkeypatch.setattr(cache, "_ts", float)
    # In play; on the final second; the reset one second later; a voided round between the two; next buy phase.
    monkeypatch.setattr(cache, "read_jsonl_zst", lambda _path: [_cast(s) for s in (40, 100, 101, 150, 210)])

    casts = cache._assign_casts("s", [dict(r) for r in ROUNDS])

    assert [(c["round"], c["t"]) for c in casts] == [(1, 10.0), (1, 70.0), (2, -20.0)]


def test_samples_skip_a_position_last_seen_in_an_earlier_round():
    parser = cache._SeriesParser("s")
    parser.round = {"round": 2, "start_ts": 200.0, "freeze_end_ts": 230.0}
    parser.alive = {"seen": True, "stale": True}
    parser.last_pos = {"seen": (1, 2, 231.0), "stale": (3, 4, 90.0)}
    parser.pending_samples = [5]

    parser._take_samples(236.0)

    assert [(s["player_id"], s["lag"]) for s in parser.samples] == [("seen", 4.0)]


def _team_casts(xs, series="s", agent="killjoy", ability="turret", view=(1, 0)):
    return pd.DataFrame([{"series_id": series, "game_id": "g", "round": n, "player_id": "p", "agent": agent,
                          "ability": ability, "x": x, "y": 0.0, "view_x": view[0], "view_y": view[1]}
                         for n, x in enumerate(xs, 1)])


def test_used_by_needs_two_rounds_near_the_spot():
    spot = SimpleNamespace(ability="turret", x=0.0, y=0.0, line_aim=None)

    assert backtest.used_by(spot, _team_casts([500, 550]))
    assert not backtest.used_by(spot, _team_casts([500]))
    assert not backtest.used_by(spot, _team_casts([700, 750]))
    assert not backtest.used_by(spot, _team_casts([500, 550], ability="alarmbot"))


def test_used_by_compares_walls_by_aim():
    spot = SimpleNamespace(ability="toxic-screen", x=0.0, y=0.0, line_aim=0.0)

    assert backtest.used_by(spot, _team_casts([900, 950], ability="toxic-screen"))
    assert not backtest.used_by(spot, _team_casts([0, 50], ability="toxic-screen", view=(0, 1)))


def test_other_teams_leaves_out_shared_players_first_matches_and_short_records(monkeypatch):
    def rounds(team, player, count, series):
        return [{"series_id": series, "game_id": "g" + series, "round": n, "player_id": player, "team_id": team,
                 "agent": "killjoy", "date": "2026-03-01" if series.endswith("1") else "2026-03-02"}
                for n in range(1, count + 1)]

    pr = pd.DataFrame(rounds("kept", "a", 5, "k1") + rounds("kept", "a", 25, "k2")
                      + rounds("short", "b", 25, "s1") + rounds("short", "b", 10, "s2")
                      + rounds("shared", "ours", 5, "o1") + rounds("shared", "ours", 25, "o2"))
    casts = pr.drop(columns=["team_id", "date"]).assign(ability="turret", x=0.0, y=0.0)
    asked = {}
    monkeypatch.setattr(utility, "scope", lambda map_name, **kw: (asked.update(kw), (casts, pr))[1])

    others = backtest.other_teams("haven", {"team_id": "me", "start": "2026-03-01", "players": ["ours"]}, "defender", 22)

    assert asked["exclude_team"] == "me" and asked["after"] == "2026-03-01"
    assert [(agents, len(every), len(cut)) for agents, every, cut in others] == [({"killjoy"}, 25, 22)]


def test_control_compares_only_teams_on_the_same_agent_and_reports_the_gap():
    spot = SimpleNamespace(agent="killjoy", ability="turret", x=0.0, y=0.0, line_aim=None)
    near, far = _team_casts([0, 50]), _team_casts([5000, 5050])
    others = [({"killjoy"}, near, near), ({"killjoy"}, far, None), ({"cypher"}, near, near)]

    known = backtest.control_rows([spot], "agents", [True], others, {"team_id": "a", "map": "haven"})
    before = backtest.control_rows([spot], "before", [True], others, {"team_id": "a", "map": "haven"})

    assert (known[0]["others"], known[0]["others_share"], known[0]["equal"]) == (2, 0.5, 1)
    assert (before[0]["others"], round(before[0]["others_share"], 2)) == (3, 0.67)
    result = backtest.compare_with_others(pd.DataFrame(known), "agents")
    assert (result["team"], result["others"], result["gap"]) == (1.0, 0.5, 0.5)
    assert backtest.compare_with_others(pd.DataFrame(known), "before") is None


def test_first_series_breaks_a_date_tie_the_same_way_every_time():
    rows = [{"series_id": s, "date": "2026-03-01", "agent": a} for s, a in (("b", "jett"), ("a", "sova"))]

    assert backtest.first_series(pd.DataFrame(rows)) == ("a", ["sova"])
    assert backtest.first_series(pd.DataFrame(rows[::-1])) == ("a", ["sova"])


def test_mean_interval_resamples_players_when_given():
    values = pd.Series([0.0] * 10 + [1.0] * 10)
    same_player = pd.Series(["a"] * 10 + ["b"] * 10)

    mean, low, high = evaluate.mean_ci(values, same_player)
    _, row_low, row_high = evaluate.mean_ci(values)

    assert mean == 0.5
    assert (low, high) == (0.0, 1.0)  # two players only: the interval must span both
    assert row_low > low and row_high < high


def test_league_opening_counts_only_the_league_rounds_given(monkeypatch):
    kills = pd.DataFrame({"series_id": ["s1", "s2"], "game_id": "g", "round": 1, "player_id": "p",
                          "side": "defender", "opening": [True, False]})
    monkeypatch.setattr(utility, "operator_kills", lambda _map: kills)
    league = kills[kills.series_id == "s2"][["series_id", "game_id", "round", "player_id"]]

    assert utility._league_opening("split", "defender") == 0.5
    assert utility._league_opening("split", "defender", league) == 0.0


def _spot(**changes):
    values = dict(agent="killjoy", ability="turret", x=0.0, y=0.0, rounds=20, of_rounds=40, callout="B Site", players=["p"],
                  bands={"0-20 s": 1.0}, series=4, points=np.zeros((2, 2)))
    return utility.Spot(**{**values, **changes})


def test_spots_level_at_the_cap_are_all_shown_in_any_order():
    spots = [_spot(x=1000.0 * n, rounds=20 if n < 3 else 14) for n in range(5)] + [_spot(x=9000.0, rounds=10)]

    for order in (spots, spots[::-1]):
        assert sorted(s.x for s in scout.shown(order)) == [0.0, 1000.0, 2000.0, 3000.0, 4000.0]


def test_moved_marker_keeps_its_aim(monkeypatch):
    item = scout.Item(1, _spot(aim=0.0), "own")
    report = SimpleNamespace(items=[item], map_name="synthetic", side="defender")
    monkeypatch.setattr(scout, "_uv", lambda _map, x, y: (np.asarray(x) / 100, np.asarray(y) / 100))
    monkeypatch.setattr(scout, "_attrs", lambda _item: "")

    def slope(marker):
        monkeypatch.setattr(scout, "_marker_positions", lambda _report: ([(0.0, 0.0)], [marker]))
        line = scout._markers(report).split('class="aimline" ')[1].split("/>")[0]
        x1, y1, x2, y2 = (float(part.split('"')[1]) for part in line.split()[:4])
        return math.degrees(math.atan2(y2 - y1, x2 - x1))

    assert abs(slope((0.0, 0.0)) - slope((0.0, 5.0))) < 1.0


def test_tooltip_data_cannot_close_its_script_element():
    item = scout.Item(1, _spot(players=["</script><b>x"]), "own")
    data = scout._tooltip_data(SimpleNamespace(items=[item], side="defender"))

    assert "<" not in data
    assert json.loads(data)["1"]["p"] == "By </script><b>x"


def test_a_site_without_a_living_defender_has_no_retake_rate():
    site = {"zone": "B", "plants": 2, "retake_plants": 0, "left_out": 2, "won": 0, "total_rounds": 20, "defuses": 0,
            "t_med": 40.0, "league": {"share": 0.3, "won": 30, "total": 100}, "alive_threshold": 4,
            "alive_high": {"won": 0, "rounds": 0}, "alive_low": {"won": 0, "rounds": 0}}
    report = SimpleNamespace(side="defender", kicker="Opponent scouting", self_scout=False,
                             post_plant={"sites": [site], "no_plant": {"rounds": 18, "won": 9}})

    page = scout._retakes_section(report)

    assert "no plant with a defender still alive" in page
    assert "0 of 0, below" not in page
