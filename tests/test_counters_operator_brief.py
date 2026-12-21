import math
import re

import numpy as np
import pandas as pd
import pytest

from carryover import maps, scout, utility


def _spot(agent="cypher", ability="cyber-cage", x=100, y=100, rounds=34, of_rounds=38,
          bands=None, callout="C Site", players=None):
    return utility.Spot(
        agent=agent,
        ability=ability,
        x=x,
        y=y,
        rounds=rounds,
        of_rounds=of_rounds,
        callout=callout,
        players=players or ["Cypher Player"],
        bands=bands or {"Buy phase": 1.0},
        series=4,
        points=np.array([[x, y]]),
        near=f"{callout}, toward C Main",
    )


def _angle_kills(rows):
    columns = ["series_id", "game_id", "round", "player_id", "t", "x", "y", "vx", "vy", "opening"]
    return pd.DataFrame(rows, columns=columns)


def test_ability_counter_covers_every_placeable_side_pair_with_valid_text():
    expected = {(side, ability) for side in utility.SIDES for abilities in utility.PLACEABLE.values()
                for ability in abilities}

    assert set(scout.ABILITY_COUNTER) == expected
    for pair, entry in scout.ABILITY_COUNTER.items():
        assert isinstance(entry, tuple) and len(entry) == 2, pair
        thing, action = entry
        assert isinstance(thing, str) and thing.strip(), pair
        assert isinstance(action, str) and action.strip(), pair
        assert not action.endswith(".."), pair


def test_cyber_cage_counter_uses_location_timing_and_round_count():
    text = scout._counter(_spot(), "defender")

    assert text.startswith("Expect a Cyber Cage thrown from C Site, a spot other teams rarely throw it from; "
                           "where it lands varies, set before the round starts.")
    assert text.endswith("(34 of 38 rounds with Cypher).")
    assert ".." not in text


def test_late_counter_adds_late_sentence_only_for_late_main_band():
    late = scout._counter(_spot(bands={"40 s+": 1.0}), "defender")
    buy_phase = scout._counter(_spot(bands={"Buy phase": 1.0}), "defender")

    assert scout.LATE[("defender", "40 s+")].rstrip(".") in late
    assert scout.LATE[("defender", "40 s+")] not in buy_phase


def test_unknown_ability_counter_falls_back_to_family_text_and_count():
    text = scout._counter(_spot(ability="made-up-ability"), "defender")

    assert text.startswith("Plan the entry around it:")
    assert text.endswith("(34 of 38 rounds with Cypher).")


def test_lead_without_own_or_standard_setups_returns_empty_headline():
    league = scout.Item(1, _spot(), "league")

    assert scout._lead("Cloud9", "haven", [league]) == (
        "No placeable utility set-up reached the threshold.", ""
    )


def test_lead_ranks_own_setup_and_mentions_defense_rounds():
    item = scout.Item(1, _spot(), "own")

    lead, note = scout._lead("Cloud9", "haven", [item])

    assert lead.startswith("Their own: expect Cypher's")
    assert "34 of 38 defense rounds" in lead
    assert note.startswith("Other teams rarely throw it from that spot")


def test_standard_lead_note_names_the_strongest_own_setup():
    standard = scout.Item(1, _spot(rounds=30), "standard")
    own = scout.Item(2, _spot(ability="trapwire", rounds=8), "own")

    lead, note = scout._lead("Cloud9", "haven", [own, standard])

    assert lead.startswith("Their own: expect Cypher's Trapwire")
    assert note.startswith("Other teams rarely set it there")
    assert "Their most used set-up is a league standard" in note


def test_only_standard_setup_has_the_singular_league_note():
    standard = scout.Item(1, _spot(), "standard")

    _, note = scout._lead("Cloud9", "haven", [standard])

    assert note == "Cypher's Cyber Cage is a league standard: prepare the usual answer."


def test_lead_uses_attack_rounds_for_attacker_side():
    own = scout.Item(1, _spot(), "own")

    lead, _ = scout._lead("Cloud9", "haven", [own], side="attacker")

    assert "34 of 38 attack rounds" in lead


def test_operator_angle_aggregates_named_locations_and_opening_times(monkeypatch):
    monkeypatch.setattr(maps, "callout", lambda map_name, x, y: "A Sewer" if x < 500 else "A Lobby")
    monkeypatch.setattr(
        maps,
        "callouts",
        lambda map_name: [
            {"name": "A Sewer", "x": 100, "y": 0},
            {"name": "A Lobby", "x": 900, "y": 0},
        ],
    )
    kills = _angle_kills([
        ("s1", "g1", 1, "p1", 6, 100, 20, 900, 20, True),
        ("s1", "g1", 1, "p1", 8, 110, 30, 910, 30, True),
        ("s1", "g1", 2, "p1", 30, 120, 40, 920, 40, False),
    ])

    angle, = utility.operator_angles(kills, "synthetic", {"p1": "Player One"})

    assert (angle.frm, angle.to) == ("A Sewer", "A Lobby")
    assert (angle.kills, angle.rounds, angle.opening, angle.t_med) == (3, 2, 2, 8)
    assert (angle.x, angle.y, angle.vx, angle.vy) == (100, 0, 900, 0)


def test_operator_angle_requires_enough_kills_across_two_rounds(monkeypatch):
    monkeypatch.setattr(maps, "callout", lambda map_name, x, y: "A Sewer" if x < 500 else "A Lobby")
    monkeypatch.setattr(maps, "callouts", lambda map_name: [])
    same_round = _angle_kills([
        ("s1", "g1", 1, "p1", 6, 100, 0, 900, 0, False),
        ("s1", "g1", 1, "p1", 8, 100, 0, 900, 0, False),
        ("s1", "g1", 1, "p1", 30, 100, 0, 900, 0, False),
    ])
    too_few = same_round.iloc[:utility.OP_ANGLE_KILLS - 1]

    assert utility.operator_angles(same_round, "synthetic", {}) == []
    assert utility.operator_angles(too_few, "synthetic", {}) == []


def test_operator_angle_drops_unmeasured_victims_and_handles_missing_column(monkeypatch):
    monkeypatch.setattr(maps, "callout", lambda map_name, x, y: "A Sewer" if x < 500 else "A Lobby")
    monkeypatch.setattr(
        maps,
        "callouts",
        lambda map_name: [
            {"name": "A Sewer", "x": 100, "y": 0},
            {"name": "A Lobby", "x": 900, "y": 0},
        ],
    )
    kills = _angle_kills([
        ("s1", "g1", 1, "p1", 6, 100, 0, 900, 0, True),
        ("s1", "g1", 2, "p1", 8, 100, 0, 900, 0, False),
        ("s1", "g1", 3, "p1", 30, 100, 0, np.nan, 0, False),
        ("s1", "g1", 4, "p1", 35, 100, 0, 900, np.nan, False),
    ])
    angle, = utility.operator_angles(kills, "synthetic", {})

    assert angle.kills == 2
    assert angle.rounds == 2
    assert utility.operator_angles(kills.drop(columns="vx"), "synthetic", {}) == []


def test_operator_angles_are_sorted_by_kills_and_capped_at_four(monkeypatch):
    locations = {}

    def callout(map_name, x, y):
        return f"L{int(x)}"

    rows = []
    expected_counts = [6, 5, 4, 3, 2]
    for pair, count in enumerate(expected_counts):
        source_x, target_x = 100 + pair * 100, 600 + pair * 100
        locations[f"L{source_x}"] = {"name": f"L{source_x}", "x": source_x, "y": 0}
        locations[f"L{target_x}"] = {"name": f"L{target_x}", "x": target_x, "y": 0}
        for i in range(count):
            rows.append(("s1", "g1", i % 2 + 1, "p1", i + 1, source_x, 0, target_x, 0, False))
    monkeypatch.setattr(maps, "callout", callout)
    monkeypatch.setattr(maps, "callouts", lambda map_name: list(locations.values()))

    angles = utility.operator_angles(_angle_kills(rows), "synthetic", {})

    assert [angle.kills for angle in angles] == [6, 5, 4, 3]
    assert len(angles) == 4


def test_clock_formats_seconds_and_clamps_negative_time():
    assert utility.clock(0) == "0:00"
    assert utility.clock(8.4) == "0:08"
    assert utility.clock(75) == "1:15"
    assert utility.clock(-3) == "0:00"


def test_operator_holders_include_opening_median_and_nan_without_kills(monkeypatch):
    pr = pd.DataFrame([
        ("s1", "g1", 1, "p1", "jett", "operator", "defender"),
        ("s1", "g1", 2, "p1", "jett", "operator", "defender"),
        ("s1", "g1", 1, "p2", "chamber", "operator", "defender"),
        ("s1", "g1", 2, "p2", "chamber", "operator", "defender"),
    ], columns=["series_id", "game_id", "round", "player_id", "agent", "primary", "side"])
    kills = pd.DataFrame([
        ("s1", "g1", 1, "p1", "defender", 100, 100, 8, True),
        ("s1", "g1", 2, "p1", "defender", 110, 100, 30, False),
    ], columns=["series_id", "game_id", "round", "player_id", "side", "x", "y", "t", "opening"])
    monkeypatch.setattr(utility, "operator_kills", lambda map_name: kills)
    monkeypatch.setattr(utility, "player_names", lambda: {"p1": "Holder One", "p2": "Holder Two"})
    monkeypatch.setattr(maps, "callout", lambda *args, **kwargs: "Test")

    profile = utility.operator_profile(pr, "synthetic", "defender")
    by_name = {holder["name"]: holder for holder in profile.holders}

    assert by_name["Holder One"]["opening"] == 1
    assert by_name["Holder One"]["t_med"] == pytest.approx(19)
    assert by_name["Holder Two"]["opening"] == 0
    assert math.isnan(by_name["Holder Two"]["t_med"])


def _report():
    own = _spot(x=10, y=10)
    league = _spot(ability="alarmbot", x=20, y=20, callout="A Main")
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
        players=["Operator Player"], x=100, y=0, vx=900, vy=0,
    )
    op = utility.OpProfile(
        holders=[{"name": "Operator Player", "agents": ["jett"], "op_rounds": 2, "rounds": 4,
                  "kills": 1, "opening": 1, "t_med": 8}],
        spots=[], league_share=0.25, rounds=4, angles=[angle], league_opening=0.5,
    )
    return scout.Report(
        kicker="Opponent scouting", title="Cloud9", subtitle="Haven, defense side.", map_name="haven",
        items=[scout.Item(1, own, "own"), scout.Item(2, league, "league")],
        agents=[{"agent": "cypher", "rounds": 38, "series": 4, "players": "Cypher Player"}],
        kpis=[("1", "Their own", "not a league standard")], lead="Prepare for Cyber Cage.",
        lead_note="", trust=[("60%", "of set-ups held", "Synthetic test value.")],
        evidence=["Synthetic evidence."], side="defender", op=op,
    )


def test_render_contains_brief_evidence_operator_angle_and_own_counter(monkeypatch):
    monkeypatch.setattr(maps, "floor_png", lambda *args: (b"", (0, 0, 100, 100)))
    monkeypatch.setattr(maps, "callouts", lambda map_name: [])
    monkeypatch.setattr(scout, "_floor_distance", lambda map_name: np.zeros((maps.GRID, maps.GRID)))
    monkeypatch.setattr(scout, "_uv", lambda map_name, x, y: (x, y))

    page = scout.render(_report())

    assert '<div class="brief">Carryover scouting brief<span>Cloud9 · Haven · Defense</span></div>' in page
    assert '<p class="printfoot printonly">' in page
    noprint = page.split('<section class="noprint">', 1)[1].split("</section>", 1)[0]
    assert "Evidence and method" in noprint
    assert "How far to trust it" in noprint
    assert '<div class="key">' in page
    assert "A Sewer → A Lobby" in page
    assert page.count('class="opline"') == 1

    listing = page.split('<section class="list" id="setups">', 1)[1].split("</section>", 1)[0]
    own_row = listing.split('data-layer="own"', 1)[1].split('data-layer="league"', 1)[0]
    league_row = listing.split('data-layer="league"', 1)[1]
    assert "Counter idea:" in own_row
    assert "Counter idea:" not in league_row


def test_key_legend_tags_have_explanatory_titles():
    key = scout._key()
    tags = re.findall(r'<span class="tag [^"]+"([^>]*)>', key)

    assert tags
    assert all(re.search(r'\btitle="[^"]+"', attributes) for attributes in tags)