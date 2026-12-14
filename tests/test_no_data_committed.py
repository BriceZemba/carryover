import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_no_data", Path(__file__).resolve().parents[1] / "tools" / "check_no_data.py"
)
check_no_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_no_data)


def test_flags_data_files():
    paths = [
        "src/carryover/config.py",
        "cache/rounds.parquet",
        "val/events_2972877_grid.jsonl.zst",
        "notes/series.csv",
        "stl-hackathon-2026-grid-starter/meta/games.csv",
        "web/data/aggregates.json",
    ]
    assert check_no_data.violations(paths) == [
        "cache/rounds.parquet",
        "val/events_2972877_grid.jsonl.zst",
        "notes/series.csv",
        "stl-hackathon-2026-grid-starter/meta/games.csv",
    ]


def test_repository_has_no_data():
    assert check_no_data.violations(check_no_data.tracked_and_staged()) == []
