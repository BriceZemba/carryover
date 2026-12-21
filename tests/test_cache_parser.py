from copy import deepcopy
from datetime import datetime, timedelta, timezone

from carryover import cache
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


def _plant_game() -> dict:
    game = _game()
    game["teams"][0]["players"].append({
        "id": "player-second",
        "name": "Second",
        "alive": True,
        "position": {"x": 5, "y": 6},
        "character": {"id": "jett"},
        "inventory": {"items": []},
    })
    game["teams"][0]["players"].append({
        "id": "player-stale",
        "name": "Stale",
        "alive": True,
        "position": {"x": 70, "y": 80},
        "character": {"id": "sage"},
        "inventory": {"items": []},
    })
    return game


def _without_positions(game: dict) -> dict:
    state = deepcopy(game)
    for team in state["teams"]:
        for player in team["players"]:
            player["position"] = None
    return state


def _plant_feed(end_seconds: int = 33) -> tuple[list[dict], dict]:
    game = _plant_game()
    round_game = deepcopy(game)
    round_game["teams"][0]["players"][2]["position"] = None
    no_positions = _without_positions(round_game)
    at_29 = deepcopy(round_game)
    at_29["teams"][0]["players"][1]["position"] = {"x": 29, "y": 39}
    events = [
        (0, "series-started-game", game, {"includes_full_state": True}),
        (10, "game-started-round", round_game, {}),
        (15, "round-ended-freezetime", round_game, {}),
        (17, "position-update", round_game, {}),
        (18, "player-killed-player", round_game, {"actor": {"id": "player-killer"},
                                                      "target": {"id": "player-victim"}}),
        (20, "player-completed-plantBomb", no_positions, {"actor": {"id": "player-killer"}}),
        (24, "player-killed-player", no_positions, {"actor": {"id": "player-second"},
                                                      "target": {"id": "player-killer"}}),
    ]
    if end_seconds >= 30:
        events.extend([
            (29, "position-update", at_29, {}),
            (30, "position-update", None, {}),
            (31, "team-won-round", no_positions, {"actor": {"id": "team-attackers"}}),
            (end_seconds, "game-ended-round", no_positions, {}),
        ])
    else:
        events.extend([
            (end_seconds - 1, "team-won-round", no_positions, {"actor": {"id": "team-attackers"}}),
            (end_seconds, "game-ended-round", no_positions, {}),
        ])
    return events, game


def _parse_plant_feed(disable_snapshots: bool = False, end_seconds: int = 33) -> _SeriesParser:
    parser = _SeriesParser(SERIES_ID)
    if disable_snapshots:
        parser._plant_position_snapshot = lambda *args: None
        parser._take_plant_snapshots = lambda *args: None
    events, _ = _plant_feed(end_seconds)
    for seconds, event_type, game, kwargs in events:
        _feed_event(parser, seconds, event_type, game, **kwargs)
    parser.finish()
    return parser


def test_plant_positions_capture_alive_players_and_preserve_existing_tables():
    parser = _parse_plant_feed()
    legacy = _parse_plant_feed(disable_snapshots=True)

    for table in ("rounds", "samples", "kills", "actions"):
        assert getattr(parser, table) == getattr(legacy, table)

    at_plant = [row for row in parser.plant_positions if row["dt"] == 0]
    after_plant = [row for row in parser.plant_positions if row["dt"] == 10]
    assert {row["player_id"] for row in at_plant} == {"player-killer", "player-second"}
    assert {row["player_id"] for row in after_plant} == {"player-second"}
    assert {(row["dt"], row["t"], row["x"], row["y"], row["lag"]) for row in at_plant} == {
        (0, 5, 1, 2, 2), (0, 5, 5, 6, 2),
    }
    assert [(row["dt"], row["t"], row["x"], row["y"], row["lag"]) for row in after_plant] == [
        (10, 15, 29, 39, 1),
    ]


def test_plant_positions_skip_postplant_snapshot_when_round_ends_first():
    parser = _parse_plant_feed(end_seconds=25)

    assert {row["dt"] for row in parser.plant_positions} == {0}


def test_parse_series_applies_game_and_last_attempt_filters_to_plant_positions(monkeypatch):
    def round_row(game_id, started):
        return {"series_id": SERIES_ID, "game_id": game_id, "round": 1,
                "round_start_ts": started, "start_ts": started, "freeze_end_ts": started + 5,
                "winner_team": "team-attackers"}

    class FakeParser:
        def __init__(self, _series_id):
            self.rolled_back = {"rolled-back"}
            self.games = [{"game_id": "played"}, {"game_id": "not-played"},
                          {"game_id": "rolled-back"}]
            self.rounds = [round_row("played", 10), round_row("played", 20),
                           round_row("not-played", 30), round_row("rolled-back", 40)]
            self.player_rounds = []
            self.samples = []
            self.kills = []
            self.actions = []
            self.plant_positions = [
                {"game_id": game, "round": 1, "round_start_ts": started, "player_id": "p"}
                for game, started in (("played", 10), ("played", 20), ("not-played", 30),
                                      ("rolled-back", 40))
            ]

        def feed(self, _envelope):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(cache, "_SeriesParser", FakeParser)
    monkeypatch.setattr(cache, "read_jsonl_zst", lambda _path: [])
    monkeypatch.setattr(cache, "played_games", lambda _series_id: {"played", "rolled-back"})
    monkeypatch.setattr(cache, "_assign_casts", lambda _series_id, _rounds: [])

    result = cache.parse_series(SERIES_ID)

    assert [row["start_ts"] for row in result["rounds"]] == [20]
    assert result["games"] == [{"game_id": "played"}]
    assert result["plant_positions"] == [
        {"game_id": "played", "round": 1, "round_start_ts": 20, "player_id": "p"},
    ]


def test_cache_manifest_records_postplant_snapshot_time(monkeypatch, tmp_path):
    class Completed:
        def result(self):
            return {"plant_positions": 2}

    class InlinePool:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def submit(self, _function, _series_id):
            return Completed()

    monkeypatch.setattr(cache, "ProcessPoolExecutor", lambda **_kwargs: InlinePool())
    monkeypatch.setattr(cache, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(cache, "_build_one", lambda _series_id: {"plant_positions": 2})
    monkeypatch.setattr(cache.config, "CACHE_DIR", tmp_path)

    manifest = cache.build([SERIES_ID], workers=1)

    assert manifest["postplant_t"] == 10
    assert manifest["rows"] == {"plant_positions": 2}