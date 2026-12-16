from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from carryover import backtest, scout, utility
from carryover.utility import Spot


def _spot(agent="cypher", ability="trapwire", x=0, y=0, rounds=30, of_rounds=100):
    return Spot(
        agent=agent,
        ability=ability,
        x=x,
        y=y,
        rounds=rounds,
        of_rounds=of_rounds,
        callout="Test",
        players=[],
        bands={"0-20 s": 1.0},
        series=1,
        points=np.zeros((1, 2)),
    )


def test_shown_drops_spots_below_minimum_and_keeps_boundary():
    below = _spot(rounds=14, of_rounds=100)
    boundary = _spot(rounds=15, of_rounds=100)

    assert scout.shown([below, boundary]) == [boundary]


def test_shown_keeps_top_spots_per_agent_in_share_order():
    spots = [_spot(rounds=rounds, of_rounds=100) for rounds in (30, 70, 50, 90, 60, 80)]

    shown = scout.shown(spots)

    assert shown == sorted(spots, key=lambda spot: -spot.share)[:scout.PER_AGENT]


@pytest.mark.xfail(reason="shown() orders agents using above-threshold spots even when those spots are dropped by the per-agent cap.")
def test_shown_orders_agents_by_the_busiest_kept_spot():
    capped_agent = [
        _spot(agent="cypher", rounds=rounds, of_rounds=100)
        for rounds in (90, 80, 70, 60)
    ]
    capped_agent.append(_spot(agent="cypher", rounds=150, of_rounds=1000))
    busier_agent = [_spot(agent="jett", rounds=250, of_rounds=500)]

    shown = scout.shown(capped_agent + busier_agent)

    assert [spot.agent for spot in shown][0] == "jett"


def test_same_matches_at_twice_spot_radius_but_not_beyond_or_other_ability():
    origin = _spot(x=0, y=0)
    at_limit = _spot(x=2 * utility.SPOT_RADIUS, y=0)
    beyond = _spot(x=2 * utility.SPOT_RADIUS + 0.01, y=0)
    other_ability = _spot(ability="cyber-cage", x=0, y=0)

    assert scout._same(origin, at_limit)
    assert not scout._same(origin, beyond)
    assert not scout._same(origin, other_ability)


def test_compare_recall_uses_shown_actual_spots_and_sorts_actual_agents():
    actual = [
        _spot(agent="raze", x=0),
        _spot(agent="cypher", x=1000),
        _spot(agent="jett", x=2000),
    ]
    prediction = [_spot(agent="cypher", x=1000)]

    result = scout.compare(prediction, actual)

    assert result["recall"] == (1, 3)
    assert result["agents"] == ["cypher", "jett", "raze"]


def test_compare_precision_excludes_unplayed_predicted_agents():
    actual = [_spot(agent="cypher", x=0)]
    prediction = [
        _spot(agent="cypher", x=0),
        _spot(agent="cypher", x=5000),
        _spot(agent="jett", x=10000),
    ]

    result = scout.compare(prediction, actual)

    assert result["precision"] == (1, 2)


def test_spread_separates_identical_points_without_mutating_input():
    points = np.array([[10.0, 20.0], [10.0, 20.0]])
    original = points.copy()

    spread = scout._spread(points, 3.0)

    assert np.linalg.norm(spread[0] - spread[1]) >= 6.0 - 0.01
    assert np.array_equal(points, original)


def test_spread_leaves_distant_points_unchanged():
    points = np.array([[0.0, 0.0], [20.0, 0.0]])

    assert np.array_equal(scout._spread(points, 3.0), points)


def test_resolve_accepts_id_and_matches_name_case_insensitively():
    names = {"player-1": "Cloud9 Player"}

    assert scout._resolve(names, "player-1", "player") == "player-1"
    assert scout._resolve(names, "cLoUd9 pLaYeR", "player") == "player-1"


def test_resolve_unknown_name_exits_with_the_name_in_message():
    with pytest.raises(SystemExit, match="Missing Player"):
        scout._resolve({"player-1": "Known Player"}, "Missing Player", "player")


def test_resolve_duplicate_name_chooses_most_series_and_prints_note(monkeypatch, capsys):
    monkeypatch.setattr(utility, "series_counts", lambda kind: {"player-1": 2, "player-2": 5})

    result = scout._resolve({"player-1": "Shared Name", "player-2": "shared name"}, "SHARED NAME", "player")

    assert result == "player-2"
    assert "2 players named 'SHARED NAME'" in capsys.readouterr().out


def test_backtest_restrict_keeps_requested_agents_in_original_order():
    spots = [_spot(agent=agent) for agent in ("jett", "cypher", "raze", "jett")]

    assert backtest._restrict(spots, {"jett", "raze"}) == [spots[0], spots[2], spots[3]]


def test_backtest_cohorts_selects_only_qualifying_roster_arrivals(monkeypatch):
    def move(team_id, first):
        return SimpleNamespace(after=SimpleNamespace(team_id=team_id, first=first))

    synthetic_moves = [
        move("team-two", "2026-03-05"),
        move("team-two", "2026-03-28"),
        move("team-one", "2026-04-10"),
        move("team-old", "2025-06-02"),
        move("team-old", "2025-06-20"),
        move("team-empty", "2026-07-01"),
        move("team-empty", "2026-07-20"),
    ]
    rosters = pd.DataFrame([
        ("val", "team-two", "before", "old-player"),
        ("val", "team-two", "first", "player-b"),
        ("val", "team-two", "first", "player-a"),
        ("val", "team-two", "later", "later-player"),
        ("scrim", "team-two", "first", "not-val-player"),
        ("val", "team-old", "old-series", "old-team-player"),
        ("val", "team-empty", "empty-before", "empty-player"),
    ], columns=["title", "team_id", "series_id", "player_id"])
    dates = {
        "before": "2026-03-04",
        "first": "2026-03-06",
        "later": "2026-03-20",
        "old-series": "2025-07-01",
        "empty-before": "2026-06-30",
    }
    monkeypatch.setattr(backtest, "moves", lambda: synthetic_moves)
    monkeypatch.setattr(utility, "series_dates", lambda: dates)
    monkeypatch.setattr(backtest.pd, "read_csv", lambda *args, **kwargs: rosters.copy())

    cohorts = backtest.cohorts()

    assert cohorts == [{"team_id": "team-two", "start": "2026-03-05", "players": ["player-a", "player-b"], "new": 2}]