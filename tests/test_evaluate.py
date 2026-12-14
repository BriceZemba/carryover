import math

import pandas as pd
import pytest

from carryover import evaluate


def test_wilson_returns_known_interval_and_nan_for_empty_sample():
    low, high = evaluate.wilson(5, 10)

    assert low == pytest.approx(0.236590, abs=1e-6)
    assert high == pytest.approx(0.763410, abs=1e-6)
    assert all(math.isnan(value) for value in evaluate.wilson(0, 0))


def test_gain_is_zero_without_before_rounds_and_uses_log2():
    prior = {"a": 0.25, "b": 0.75}

    assert evaluate.gain([], ["a", "a"], prior, alpha=2) == 0.0
    gain = evaluate.gain(["a", "a"], ["a", "a"], prior, alpha=2)

    assert gain > 0
    assert gain == pytest.approx(math.log2(2.5))


def test_prior_supports_single_grouping_column_and_excludes_players_rounds(monkeypatch):
    rounds = pd.DataFrame(
        [
            {"player_id": "p1", "series_id": "s1", "agent": "jett", "primary": "vandal"},
            {"player_id": "p1", "series_id": "s2", "agent": "jett", "primary": "vandal"},
            {"player_id": "p1", "series_id": "s3", "agent": "sage", "primary": "vandal"},
            {"player_id": "p2", "series_id": "s4", "agent": "jett", "primary": "vandal"},
            {"player_id": "p2", "series_id": "s5", "agent": "sage", "primary": "vandal"},
            {"player_id": "p2", "series_id": "s6", "agent": "sage", "primary": "vandal"},
        ]
    )
    empty_spatial = pd.DataFrame(columns=["player_id", "series_id", "map", "side", "agent", "x", "y"])
    monkeypatch.setattr(evaluate.habits, "player_rounds", lambda: rounds)
    monkeypatch.setattr(evaluate.habits, "first_contacts", lambda: empty_spatial)
    monkeypatch.setattr(evaluate.habits, "setups", lambda: empty_spatial)

    tables = evaluate.Tables()
    prior = tables.prior("H1 main role", (), "p1")

    assert sum(prior.values()) == pytest.approx(1.0)
    assert prior["Duelist"] == pytest.approx(0.4)
    assert prior["Sentinel"] == pytest.approx(0.6)