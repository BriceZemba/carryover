import numpy as np
import pandas as pd

from carryover import backtest, utility
from carryover.utility import Spot


def _spot(agent, x=0):
    return Spot(
        agent=agent,
        ability="trapwire",
        x=x,
        y=0,
        rounds=20,
        of_rounds=100,
        callout="Test",
        players=[],
        bands={"0-20 s": 1.0},
        series=1,
        points=np.zeros((1, 2)),
    )


def _round(series_id, date, game_id, round_number, agent):
    return {
        "series_id": series_id,
        "game_id": game_id,
        "round": round_number,
        "player_id": f"player-{agent}",
        "team_id": "team",
        "side": "defender",
        "map": "ascent",
        "agent": agent,
        "date": date,
    }


def _configure_run(monkeypatch, tmp_path, first_rounds, later_rounds):
    rows = [
        _round("first", "2026-03-06", "game-first", number, agent)
        for number in first_rounds
        for agent in ("cypher", "jett")
    ] + [
        _round("later", "2026-03-07", "game-later", number, agent)
        for number in later_rounds
        for agent in ("cypher", "raze")
    ]
    actual_pr = pd.DataFrame(rows)
    actual_casts = actual_pr[["series_id", "game_id", "round", "agent"]].copy()
    actual_casts.attrs.update(map="ascent", side="defender")
    history_pr = pd.DataFrame([_round("history", "2026-02-01", "game-history", 1, "cypher")])
    history_casts = history_pr[["series_id", "game_id", "round", "agent"]].copy()
    history_casts.attrs.update(map="ascent", side="defender")

    monkeypatch.setattr(backtest, "cohorts", lambda: [{"team_id": "team", "start": "2026-03-01", "players": ["p1", "p2"]}])
    monkeypatch.setattr(backtest.habits, "player_rounds", lambda: actual_pr.copy())

    def fake_scope(map_name, team_id=None, players=None, before=None, after=None, side=None):
        return (actual_casts.copy(), actual_pr.copy()) if after else (history_casts.copy(), history_pr.copy())

    monkeypatch.setattr(utility, "scope", fake_scope)
    monkeypatch.setattr(backtest, "bt_path", lambda side: tmp_path / f"{side}.parquet")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, *args, **kwargs: None)

    spot_inputs = []

    def fake_spots(casts, rounds, min_rounds=2):
        spot_inputs.append((set(casts.series_id), rounds.copy()))
        if "later" in set(casts.series_id):
            return [_spot("raze", x=1000)]
        return [_spot("cypher"), _spot("jett", x=100), _spot("raze", x=200)]

    league_agents = []
    monkeypatch.setattr(utility, "spots", fake_spots)
    monkeypatch.setattr(utility, "thrown_scope", lambda map_name, rounds, side: pd.DataFrame())
    monkeypatch.setattr(utility, "lineups", lambda *args, **kwargs: [])
    monkeypatch.setattr(utility, "shown_lineups", lambda lineups: lineups)
    monkeypatch.setattr(backtest, "shown", lambda spots: spots)

    def fake_league_layer(map_name, agents, *args, **kwargs):
        league_agents.append(set(agents))
        return [], pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr(backtest, "_league_layer", fake_league_layer)
    monkeypatch.setattr(backtest, "other_teams", lambda *args: [])
    return spot_inputs, league_agents


def test_first_series_uses_earliest_date_and_only_its_agents():
    rounds = pd.DataFrame([
        _round("later", "2026-03-07", "game-later", 1, "raze"),
        _round("first", "2026-03-06", "game-first", 1, "jett"),
        _round("first", "2026-03-06", "game-first", 1, "cypher"),
    ])

    assert backtest.first_series(rounds) == ("first", ["cypher", "jett"])
    assert backtest.first_series(rounds.iloc[:0]) == (None, [])


def test_after_first_filters_rounds_and_casts_preserving_cast_attrs():
    casts = pd.DataFrame({"series_id": ["first", "later"], "round": [1, 2]})
    casts.attrs.update(map="ascent", side="defender")
    rounds = pd.DataFrame({"series_id": ["first", "later"], "round": [1, 2]})

    later_casts, later_rounds = backtest._after_first(casts, rounds, "first")

    assert later_casts.series_id.tolist() == ["later"]
    assert later_rounds.series_id.tolist() == ["later"]
    assert later_casts.attrs == {"map": "ascent", "side": "defender"}


def test_run_restricts_to_first_match_agents_and_evaluates_later_matches_only(monkeypatch, tmp_path):
    spot_inputs, league_agents = _configure_run(monkeypatch, tmp_path, [1, 2], [3, 4])
    monkeypatch.setattr(backtest, "MIN_ROUNDS", 2)

    result = backtest.run("defender")

    later_series, later_rounds = spot_inputs[0]
    assert later_series == {"later"}
    assert set(later_rounds.series_id) == {"later"}
    assert result.loc[0, "rounds_after"] == 2
    assert result.loc[0, "main"] == 1
    assert result.loc[0, "players_n"] == 2
    assert league_agents[0] == {"cypher", "jett"}


def test_run_min_round_threshold_excludes_first_match_rounds(monkeypatch, tmp_path):
    spot_inputs, _ = _configure_run(monkeypatch, tmp_path, [1], [2])
    monkeypatch.setattr(backtest, "MIN_ROUNDS", 2)

    result = backtest.run("defender")

    assert result.empty
    assert spot_inputs == []


def test_run_measures_history_lineups_against_later_rounds_and_first_match_agents(monkeypatch, tmp_path):
    _configure_run(monkeypatch, tmp_path, [1, 2], [3, 4])
    monkeypatch.setattr(backtest, "MIN_ROUNDS", 2)
    calls = []

    def lineup(agent, ability, x, angle):
        return utility.Lineup(agent, ability, x, 500, angle, 3, 10, 8, "Test", "", [agent], 1)

    history = [lineup("jett", "cloudburst", 1000, 0), lineup("raze", "paint-shells", 2000, 0)]
    later = [lineup("jett", "cloudburst", 1250, 10)]

    def fake_thrown_scope(map_name, rounds, side):
        period = "history" if set(rounds.series_id) == {"history"} else "later"
        return pd.DataFrame({"period": [period]})

    def fake_lineups(casts, rounds, min_rounds=utility.MIN_SPOT_ROUNDS):
        period = casts.period.iloc[0]
        calls.append((period, min_rounds, set(rounds.series_id)))
        return history if period == "history" else later

    monkeypatch.setattr(utility, "thrown_scope", fake_thrown_scope)
    monkeypatch.setattr(utility, "lineups", fake_lineups)

    result = backtest.run("defender")

    assert result.loc[0, "lineup_n"] == 1
    assert result.loc[0, "lineup_used"] == 1
    assert ("later", 2, {"later"}) in calls


def test_run_own_counts_require_low_league_rate_as_well_as_no_nearby_standard(monkeypatch, tmp_path):
    _configure_run(monkeypatch, tmp_path, [1, 2], [3, 4])
    monkeypatch.setattr(backtest, "MIN_ROUNDS", 2)

    def fake_league_layer(map_name, agents, *args, **kwargs):
        standards, casts, rounds = [], [], []
        for agent in agents:
            standards.append(_spot(agent, x=800))
            uses = 6 if agent == "cypher" or agent == "raze" else 1
            for i in range(20):
                keys = {"series_id": f"league-{agent}-{i}", "game_id": f"league-game-{agent}-{i}", "round": 1}
                rounds.append({**keys, "agent": agent})
                if i < uses:
                    casts.append({**keys, "agent": agent, "ability": "trapwire", "x": 300, "y": 0})
        return standards, pd.DataFrame(casts), pd.DataFrame(rounds)

    monkeypatch.setattr(backtest, "_league_layer", fake_league_layer)

    result = backtest.run("defender")

    assert result.loc[0, "added_n"] == 1
    assert result.loc[0, "x_own_n"] == 1