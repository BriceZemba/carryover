import csv

from carryover import config
from carryover.moves import moves


GAMES_COLUMNS = [
    "title",
    "series_id",
    "game_id",
    "game_number",
    "map",
    "patch",
    "started_at",
    "finished",
    "winner_team_id",
    "team1_id",
    "team1_name",
    "team1_side",
    "team1_score",
    "team2_id",
    "team2_name",
    "team2_side",
    "team2_score",
    "session",
    "session_valid",
]
ROSTERS_COLUMNS = [
    "title",
    "series_id",
    "game_id",
    "game_number",
    "team_id",
    "team_name",
    "side",
    "player_id",
    "player_name",
    "character_id",
    "character_name",
    "participation_status",
    "session",
]


def _series(player_id, player_name, series_id, game_id, started_at, team_id, team_name):
    return {
        "game": {
            "title": "val",
            "series_id": series_id,
            "game_id": game_id,
            "game_number": 1,
            "map": "Ascent",
            "started_at": started_at,
        },
        "roster": {
            "title": "val",
            "series_id": series_id,
            "game_id": game_id,
            "game_number": 1,
            "team_id": team_id,
            "team_name": team_name,
            "player_id": player_id,
            "player_name": player_name,
        },
    }


def _write_meta(tmp_path, records, monkeypatch):
    monkeypatch.setattr(config, "META_DIR", tmp_path)
    with (tmp_path / "games.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GAMES_COLUMNS)
        writer.writeheader()
        writer.writerows(record["game"] for record in records)
    with (tmp_path / "rosters.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROSTERS_COLUMNS)
        writer.writeheader()
        writer.writerows(record["roster"] for record in records)


def test_moves_orders_three_series_stints_and_ignores_duplicate_games(tmp_path, monkeypatch):
    records = [
        _series("player-1", "Player One", "a-1", "game-a-1", "2025-01-03T12:00:00Z", "team-a", "Team A"),
        _series("player-1", "Player One", "a-2", "game-a-2", "2025-01-10T12:00:00Z", "team-a", "Team A"),
        _series("player-1", "Player One", "a-3", "game-a-3", "2025-01-17T12:00:00Z", "team-a", "Team A"),
        _series("player-1", "Player One", "b-1", "game-b-1", "2025-02-03T12:00:00Z", "team-b", "Team B"),
        _series("player-1", "Player One", "b-2", "game-b-2", "2025-02-10T12:00:00Z", "team-b", "Team B"),
        _series("player-1", "Player One", "b-3", "game-b-3", "2025-02-17T12:00:00Z", "team-b", "Team B"),
    ]
    records.append(
        _series("player-1", "Player One", "a-1", "game-a-1-map-2", "2025-01-04T12:00:00Z", "team-a", "Team A")
    )
    _write_meta(tmp_path, list(reversed(records)), monkeypatch)

    found = moves()

    assert len(found) == 1
    move = found[0]
    assert move.player_id == "player-1"
    assert move.player_name == "Player One"
    assert (move.before.team_id, move.before.team_name) == ("team-a", "Team A")
    assert move.before.series == ["a-1", "a-2", "a-3"]
    assert (move.after.team_id, move.after.team_name) == ("team-b", "Team B")
    assert move.after.series == ["b-1", "b-2", "b-3"]


def test_two_series_on_one_side_do_not_make_a_move(tmp_path, monkeypatch):
    records = [
        _series("player-1", "Player One", f"a-{i}", f"game-a-{i}", f"2025-01-{i * 3:02d}T12:00:00Z", "team-a", "Team A")
        for i in range(1, 3)
    ] + [
        _series("player-1", "Player One", f"b-{i}", f"game-b-{i}", f"2025-02-{i * 3:02d}T12:00:00Z", "team-b", "Team B")
        for i in range(1, 4)
    ]
    _write_meta(tmp_path, records, monkeypatch)

    assert moves() == []


def test_group_moves_are_classified_by_switch_and_month(tmp_path, monkeypatch):
    records = []
    for player_id, player_name in [("p1", "Player One"), ("p2", "Player Two"), ("p3", "Player Three")]:
        records.extend(
            _series(player_id, player_name, f"{player_id}-a-{i}", f"{player_id}-game-a-{i}", f"2025-01-{i * 3:02d}T12:00:00Z", "team-a", "Team A")
            for i in range(1, 4)
        )
        records.extend(
            _series(player_id, player_name, f"{player_id}-b-{i}", f"{player_id}-game-b-{i}", f"2025-02-{i * 3:02d}T12:00:00Z", "team-b", "Team B")
            for i in range(1, 4)
        )
    records.extend(
        _series("solo", "Solo Player", f"solo-a-{i}", f"solo-game-a-{i}", f"2025-02-{i * 3:02d}T12:00:00Z", "team-a", "Team A")
        for i in range(1, 4)
    )
    records.extend(
        _series("solo", "Solo Player", f"solo-b-{i}", f"solo-game-b-{i}", f"2025-03-{i * 3:02d}T12:00:00Z", "team-b", "Team B")
        for i in range(1, 4)
    )
    _write_meta(tmp_path, records, monkeypatch)

    found = {move.player_id: move for move in moves()}

    assert set(found) == {"p1", "p2", "p3", "solo"}
    assert all(found[player_id].group for player_id in ("p1", "p2", "p3"))
    assert found["solo"].group is False