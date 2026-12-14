"""Paths. The GRID data lives outside this repository and is never committed."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _local_settings() -> dict[str, str]:
    """Read KEY=VALUE lines from the git-ignored .env file at the repository root."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return {}
    settings = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip().strip('"')
    return settings


def _setting(key: str, default: Path) -> Path:
    # Environment variable first, then .env, then the default.
    value = os.environ.get(key) or _local_settings().get(key)
    if not value:
        return default.resolve()
    path = Path(value).expanduser()
    # Relative paths are relative to the repository root, not the working directory.
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


# Default: the official data repository cloned next to this project.
DATA_DIR = _setting("STL_DATA_DIR", REPO_ROOT.parent / "stl-hackathon-2026-grid-starter")

# Local cache built from the data. Git-ignored, never published.
CACHE_DIR = _setting("CARRYOVER_CACHE_DIR", REPO_ROOT / "cache")

META_DIR = DATA_DIR / "meta"
VAL_DIR = DATA_DIR / "val"
SUPPLEMENT_DIR = DATA_DIR / "val-ability-supplements"


def feed_path(series_id: str) -> Path:
    return VAL_DIR / f"events_{series_id}_grid.jsonl.zst"


def supplement_path(series_id: str) -> Path:
    return SUPPLEMENT_DIR / f"{series_id}.jsonl.zst"
