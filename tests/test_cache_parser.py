from datetime import datetime, timedelta, timezone

from carryover.cache import _SeriesParser


SERIES_ID = "series-1"
GAME_ID = "game-1"
BASE_TIME = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _occurred_at(seconds: int) -> str:
    return (BASE_TIME + timedelta(seconds=seconds)).isoformat()


def _game() -> dict:
    return {
        "id": GAME_ID,
        "map": {"name": "Ascent"},
        "startedAt": _occurred_at(0),
        "segments": [{"id": "round-1"}],
        "teams": [
            {
                "id": "team-attackers",
                "side": "attacker",
                "players": [
                    {
                        "id": "player-killer",
                        "name": "Killer",
                        "alive": True,
                        "position": {"x": 1, "y": 2},
                        "character": {"id": "jett"},
                        "inventory": {"items": [{"id": "vandal"}, {"id": "operator"}]},
                    }
                ],
            },
            {
                "id": "team-defenders",
                "side": "defender",
                "players": [
                    {
                        "id": "player-victim",
                        "name": "Victim",
                        "alive": True,
                        "position": {"x": 3, "y": 4},
                        "character": {"id": "sage"},
                        "inventory": {"items": [{"id": "phantom"}, {"id": "vandal"}]},
                    }
                ],
            },
        ],
    }


def _feed_event(
    parser: _SeriesParser,
    seconds: int,
    event_type: str,
    game: dict | None = None,
    *,
    includes_full_state: bool = False,
    actor: dict | None = None,
    target: dict | None = None,
) -> None:
    parser.feed(
        {
            "occurredAt": _occurred_at(seconds),
            "events": [
                {
                    "type": event_type,
                    "includesFullState": includes_full_state,
                    "actor": actor,
                    "target": target,
                    "seriesState": {"games": [game] if game else []},
                }
            ],
        }
    )


def _start_round(parser: _SeriesParser, game: dict, freeze_end_seconds: int = 15) -> None:
    _feed_event(parser, 0, "series-started-game", game, includes_full_state=True)
    _feed_event(parser, 10, "game-started-round", game)
    _feed_event(parser, freeze_end_seconds, "round-ended-freezetime", game)


def test_full_state_and_freeze_end_create_player_round_rows():
    parser = _SeriesParser(SERIES_ID)
    game = _game()

    _start_round(parser, game)

    assert len(parser.player_rounds) == 2
    assert [
        (row["player_id"], row["team_id"], row["side"], row["agent"], row["primary"])
        for row in parser.player_rounds
    ] == [
        ("player-killer", "team-attackers", "attacker", "jett", "operator"),
        ("player-victim", "team-defenders", "defender", "sage", "vandal"),
    ]


def test_killed_player_is_not_sampled_after_death_but_killer_is():
    parser = _SeriesParser(SERIES_ID)
    game = _game()
    _start_round(parser, game, freeze_end_seconds=10)

    _feed_event(
        parser,
        17,
        "player-killed-player",
        game,
        actor={"id": "player-killer"},
        target={"id": "player-victim"},
    )
    _feed_event(parser, 20, "position-update", game)

    post_death_samples = [sample for sample in parser.samples if sample["t"] > 7]
    assert post_death_samples
    assert {sample["player_id"] for sample in post_death_samples} == {"player-killer"}


def test_team_winner_and_game_ended_round_close_are_recorded():
    parser = _SeriesParser(SERIES_ID)
    game = _game()
    _start_round(parser, game)
    _feed_event(parser, 50, "team-won-round", game, actor={"id": "team-attackers"})
    _feed_event(parser, 53, "game-ended-round", game)

    assert len(parser.rounds) == 1
    assert parser.rounds[0]["winner_team"] == "team-attackers"
    assert parser.rounds[0]["end_ts"] == BASE_TIME.timestamp() + 53


def test_started_game_event_records_rollback_game_id():
    parser = _SeriesParser(SERIES_ID)

    _feed_event(parser, 0, "series-!started-game", target={"id": GAME_ID})

    assert parser.rolled_back == {GAME_ID}