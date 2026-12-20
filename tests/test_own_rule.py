import numpy as np
import pandas as pd

from carryover import scout, utility


def _spot(agent="cypher", x=0, ability="trapwire", rounds=20, of_rounds=100):
    return utility.Spot(
        agent=agent,
        ability=ability,
        x=x,
        y=0,
        rounds=rounds,
        of_rounds=of_rounds,
        callout="A Site",
        players=["Player"],
        bands={"0-20 s": 1.0},
        series=4,
        points=np.array([[x, 0]]),
        near="A Site, toward A Main",
    )


def _league_data(agent="cypher", uses=6, total=20):
    rounds, casts = [], []
    for i in range(total):
        keys = {"series_id": f"series-{agent}-{i}", "game_id": f"game-{agent}-{i}", "round": 1}
        rounds.append({**keys, "agent": agent, "player_id": f"league-{i}"})
        if i < uses:
            casts.append({**keys, "agent": agent, "ability": "trapwire", "x": 300, "y": 0})
            if i == 0:
                casts.append({**keys, "agent": agent, "ability": "trapwire", "x": 400, "y": 0})
    return pd.DataFrame(casts), pd.DataFrame(rounds)


def _report(items):
    return scout.Report(
        kicker="Test report",
        title="Test",
        subtitle="Synthetic report",
        map_name="haven",
        items=items,
        agents=[],
        kpis=[],
        lead="",
        lead_note="",
    )


def test_league_rate_counts_agent_rounds_and_casts_within_six_metres():
    casts, rounds = _league_data(uses=6)
    casts = pd.concat([casts, pd.DataFrame([
        {**casts.iloc[0].to_dict(), "ability": "cyber-cage"},
        {**casts.iloc[0].to_dict(), "agent": "jett"},
        {**casts.iloc[0].to_dict(), "x": 601},
    ])], ignore_index=True)

    assert utility.OWN_MAX_LEAGUE == 0.20
    assert utility.league_rate(_spot(), casts, rounds) == 0.30
    assert utility.league_rate(_spot(), *_league_data(uses=1)) == 0.05


def test_own_rule_uses_rate_even_when_eight_metres_from_shown_standard():
    standard = _spot(x=800)
    own = _spot(x=0)
    cases = ((6, 0.30, "standard"), (4, 0.20, "standard"), (1, 0.05, "own"))

    for uses, expected_rate, expected_layer in cases:
        casts, rounds = _league_data(uses=uses)
        item = next(it for it in scout._items([own], [standard], casts, rounds) if it.layer != "league")
        assert item.league_rate == expected_rate
        assert item.layer == expected_layer


def test_league_rate_excludes_subject_players_via_league_scope(monkeypatch):
    rounds, casts = [], []
    dates = {}
    for i in range(20):
        series = f"series-{i}"
        game = f"game-{i}"
        dates[series] = "2026-01-01"
        for player, team in (("subject", "team"), ("other", "opponent")):
            keys = {"series_id": series, "game_id": game, "round": 1, "player_id": player}
            rounds.append({**keys, "team_id": team, "map": "haven", "side": "defender", "agent": "cypher"})
            if player == "subject" or i == 0:
                casts.append({**keys, "agent": "cypher", "ability": "trapwire", "x": 300, "y": 0, "t": 1})

    monkeypatch.setattr(utility.habits, "player_rounds", lambda: pd.DataFrame(rounds))
    monkeypatch.setattr(utility, "series_dates", lambda: dates)
    monkeypatch.setattr(utility, "side_casts", lambda *args: pd.DataFrame(casts))
    monkeypatch.setattr(utility, "spots", lambda *args: [_spot(x=300)])

    _, league_casts, league_rounds = scout._league_layer(
        "haven", {"cypher"}, None, exclude_players=["subject"], side="defender")

    assert set(league_casts.player_id) == {"other"}
    assert set(league_rounds.player_id) == {"other"}
    assert utility.league_rate(_spot(), league_casts, league_rounds) == 0.05


def test_rows_and_facts_show_league_rate_and_own_tooltip():
    own = scout.Item(1, _spot(), "own", 0.05)
    standard = scout.Item(2, _spot(agent="jett", x=1000), "standard", 0.30)
    report = _report([own, standard])

    rows = scout._rows(report)
    facts = scout.facts(report)["lines"]

    assert "league here 5%" in rows
    assert "Standard: league here 30%" in rows
    assert 'title="Other teams set it within 6 m in 5% of their rounds with this agent"' in rows
    assert "set it here in under 20% of their rounds" in scout._key()
    assert any(line.startswith("[1]") and "league here 5%" in line for line in facts)
    assert any(line.startswith("[2]") and "league here 30%" in line for line in facts)


def test_unmeasured_item_does_not_claim_a_zero_league_rate():
    rows = scout._rows(_report([scout.Item(1, _spot(), "own")]))

    assert "league here:" not in rows
    assert ('title="Other teams set it here in under 20% of their rounds with this agent. For Toxic Screen, the same '
            'wall means within 15 m and 20 degrees of aim."') in rows


def test_lead_marks_rate_qualified_spot_as_own_and_names_its_rate():
    item = scout.Item(1, _spot(), "own", 0.05)

    lead, note = scout._lead("Cloud9", "haven", [item])

    assert lead.startswith("Their own: expect Cypher's")
    assert note.startswith("Other teams rarely set it there")
    assert "league here 5%" in note