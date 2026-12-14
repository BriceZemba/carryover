import numpy as np

from carryover import maps, scout
from carryover.utility import Spot


def _spot(agent, ability, x, rounds, of_rounds):
    return Spot(
        agent=agent,
        ability=ability,
        x=x,
        y=0,
        rounds=rounds,
        of_rounds=of_rounds,
        callout="Test",
        players=[],
        bands={},
        series=1,
        points=np.zeros((1, 2)),
    )


def test_callout_name_formats_regions_and_sides():
    assert maps.callout_name({"super_region": "B", "region": "Main"}) == "B Main"
    assert maps.callout_name({"super_region": "A", "region": "Site"}) == "A Site"
    assert maps.callout_name({"super_region": "Attacker Side", "region": "Spawn"}) == "Attacker Spawn"


def test_lotus_a_site_minimap_coordinates_and_callout():
    u, v = maps.to_minimap("lotus", 7736, 5557)

    assert 0 <= u.item() <= 1
    assert 0 <= v.item() <= 1
    assert maps.callout("lotus", 7736, 5557) == "A Site"


def test_shown_filters_by_share_caps_per_agent_and_orders_by_rounds():
    spots = [
        _spot("Agent A", f"a-{share}", i, rounds, 100)
        for i, (share, rounds) in enumerate(
            [(0.60, 60), (0.55, 55), (0.50, 50), (0.45, 45), (0.40, 40), (0.14, 14)]
        )
    ] + [
        _spot("Agent B", f"b-{share}", i + 10, rounds, 200)
        for i, (share, rounds) in enumerate(
            [(0.50, 100), (0.45, 90), (0.40, 80), (0.35, 70), (0.30, 60)]
        )
    ]

    shown = scout.shown(spots)

    assert [spot.agent for spot in shown] == ["Agent B"] * 4 + ["Agent A"] * 4
    assert [spot.share for spot in shown[:4]] == [0.50, 0.45, 0.40, 0.35]
    assert [spot.share for spot in shown[4:]] == [0.60, 0.55, 0.50, 0.45]
    assert all(spot.share >= 0.15 for spot in shown)

    boundary = _spot("Agent C", "boundary", 0, 15, 100)
    below = _spot("Agent C", "below", 1, 14, 100)
    assert scout.shown([boundary, below]) == [boundary]


def test_same_requires_matching_ability_within_600_units():
    origin = _spot("Agent", "trapwire", 0, 1, 1)

    assert scout._same(origin, _spot("Agent", "trapwire", 599, 1, 1))
    assert scout._same(origin, _spot("Agent", "trapwire", 600, 1, 1))
    assert not scout._same(origin, _spot("Agent", "trapwire", 601, 1, 1))
    assert not scout._same(origin, _spot("Agent", "spycam", 1, 1, 1))