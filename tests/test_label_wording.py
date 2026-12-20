import numpy as np
import pytest

from carryover import scout, utility


def _spot(agent="cypher", *, ability="cyber-cage", rounds=8, of_rounds=10, series=2,
          near="C Site, toward C Cubby"):
    return utility.Spot(
        agent=agent, ability=ability, x=1000, y=1000, rounds=rounds, of_rounds=of_rounds,
        callout="C Site", players=["Player One"], bands={"Buy phase": 1.0}, series=series,
        points=np.array([[1000, 1000]]), near=near,
    )


def _lineup(*, x=1000, y=1000, t_med=8):
    return utility.Lineup(
        agent="jett", ability="cloudburst", x=x, y=y, angle=0, rounds=3, of_rounds=10,
        t_med=t_med, callout="A Main", toward="A Site", players=["Player One"], series=2,
        vod=[], points=np.array([[x, y]]),
    )


def _report(items=None, lineups=None, op=None):
    return scout.Report(
        kicker="Opponent scouting", title="Team X", subtitle="Haven report", map_name="haven",
        items=items or [], agents=[{"agent": "cypher", "rounds": 38, "series": 4, "players": "Player One"}],
        kpis=[], lead="", lead_note="", lineups=lineups or [], op=op,
    )


def test_lead_marks_a_chosen_two_series_agent_as_thin_evidence():
    item = scout.Item(1, _spot(rounds=2, of_rounds=10, series=2), "own")

    lead, note = scout._lead("Team X", "haven", [item], agent_series={"cypher": 4})

    assert lead.startswith("Their own: expect Cypher's Cyber Cage thrown from C Site")
    assert "2 series, thin evidence" in lead


def test_lead_prefers_an_agent_with_three_series_over_a_higher_scoring_thin_setup():
    thin = scout.Item(1, _spot(rounds=9, of_rounds=10, series=2), "own")
    established = scout.Item(2, _spot(agent="raze", rounds=4, of_rounds=6, series=3), "own")

    lead, _ = scout._lead("Team X", "haven", [thin, established],
                          agent_series={"cypher": 2, "raze": 3})

    assert "Their own: expect Raze's" in lead
    assert "thin evidence" not in lead


def test_operator_headline_does_not_name_a_three_kill_angle():
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
        players=["Holder"], x=100, y=0, vx=900, vy=0,
    )
    profile = utility.OpProfile(
        holders=[{"name": "Holder", "agents": ["jett"], "op_rounds": 4, "rounds": 8,
                  "kills": 10, "opening": 2, "t_med": 8}],
        spots=[], league_share=0.5, rounds=8, angles=[angle],
    )

    assert utility.OP_LEAD_KILLS == 4
    assert "Most repeated angle" not in scout.op_lead(profile)


def test_operator_timing_uses_counts_below_ten_kills_in_headline_and_rows(monkeypatch):
    bands = {"0-20 s": 2 / 3, "20-40 s": 1 / 3, "40 s+": 0.0}
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
        players=["Holder"], x=100, y=0, vx=900, vy=0, bands=bands,
    )
    profile = utility.OpProfile(
        holders=[{"name": "Holder", "agents": ["jett"], "op_rounds": 4, "rounds": 8,
                  "kills": 3, "opening": 1, "t_med": 8, "bands": bands}],
        spots=[], league_share=0.5, rounds=8, angles=[angle],
    )
    report = _report(op=profile)
    monkeypatch.setattr(scout, "_site_letters", lambda *args: "")
    monkeypatch.setattr(scout, "_callout_labels", lambda *args: "")
    monkeypatch.setattr(scout, "_op_positions", lambda *args: np.empty((0, 2)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))

    headline = scout.op_lead(profile)
    rows = scout._operator(report, "floor.png", (0, 0, 100, 100)).split('<section class="list">', 1)[1]
    facts = "\n".join(scout.facts(report)["lines"])

    assert utility.OP_PCT_KILLS == 10
    assert "2 of 3 kills in the first 20 s" in headline
    assert rows.count('class="bandpart">2 of 3 kills in the first 20 s') == 2
    assert "Most repeated angle" not in headline
    assert "2 of 3 kills in the first 20 s" in facts


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (-8, "8 s before the round starts"),
        (-2, "at the round start"),
        (2, "at the round start"),
        (18, "18 s into the round"),
        (75, "1:15 into the round"),
    ],
)
def test_lineup_time_uses_round_start_and_seconds_language(seconds, expected):
    assert scout._lineup_time(seconds) == expected


def test_thrown_setup_row_names_its_cast_spot_not_a_nearby_side():
    report = _report([scout.Item(1, _spot(), "own")])

    row = scout._rows(report)
    facts = "\n".join(scout.facts(report)["lines"])

    assert ('<span class="loc">thrown from C Site, a spot other teams rarely throw it from; '
            'where it lands varies</span>') in row
    assert "thrown from C Site, a spot other teams rarely throw it from" in facts
    assert "C Cubby side" not in row
    assert "C Cubby side" not in facts


def test_lookalike_lineups_get_relative_cast_spot_in_row_and_facts(monkeypatch):
    report = _report(lineups=[_lineup(x=1000), _lineup(x=600)])
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))

    rows = scout._lineup_rows(report)
    facts = "\n".join(scout.facts(report)["lines"])

    assert "4 m west of L1" in rows
    assert "[L2]" in facts and "4 m west of L1" in facts