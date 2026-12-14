"""Team changes ("moves") from the official metadata.

A stint is a run of consecutive series a player played for the same team.
A move is two consecutive stints on different teams, each with at least
MIN_SERIES series. A move is a group move when GROUP_SIZE or more players
made the same switch (same old team, same new team) at the same time.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field

from . import config

MIN_SERIES = 3
GROUP_SIZE = 3

# Agent roles as published by Riot. An agent missing here is reported as "unknown".
ROLES = {
    "jett": "Duelist", "raze": "Duelist", "reyna": "Duelist", "phoenix": "Duelist",
    "yoru": "Duelist", "neon": "Duelist", "iso": "Duelist", "waylay": "Duelist",
    "sova": "Initiator", "breach": "Initiator", "skye": "Initiator", "kay/o": "Initiator",
    "fade": "Initiator", "gekko": "Initiator", "tejo": "Initiator",
    "brimstone": "Controller", "omen": "Controller", "viper": "Controller",
    "astra": "Controller", "harbor": "Controller", "clove": "Controller",
    "miks": "Controller",  # agent 30, March 2026
    "cypher": "Sentinel", "killjoy": "Sentinel", "sage": "Sentinel", "chamber": "Sentinel",
    "deadlock": "Sentinel", "vyse": "Sentinel", "veto": "Sentinel",
}


@dataclass
class Stint:
    player_id: str
    team_id: str
    team_name: str
    series: list[str] = field(default_factory=list)  # chronological
    first: str = ""
    last: str = ""


@dataclass
class Move:
    player_id: str
    player_name: str
    before: Stint
    after: Stint
    group: bool = False

    @property
    def gap_days(self) -> int:
        from datetime import datetime

        a = datetime.fromisoformat(self.before.last.replace("Z", "+00:00"))
        b = datetime.fromisoformat(self.after.first.replace("Z", "+00:00"))
        return (b - a).days


def _read(name: str) -> list[dict]:
    with open(config.META_DIR / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["title"] == "val"]


def stints() -> dict[str, list[Stint]]:
    games = {g["game_id"]: g for g in _read("games.csv")}
    names: dict[str, str] = {}
    seen: dict[str, dict[str, tuple[str, str, str]]] = defaultdict(dict)  # player -> series -> (start, team, team name)
    for r in _read("rosters.csv"):
        g = games.get(r["game_id"])
        if g is None:
            continue
        names[r["player_id"]] = r["player_name"]
        prev = seen[r["player_id"]].get(r["series_id"])
        if prev is None or g["started_at"] < prev[0]:
            seen[r["player_id"]][r["series_id"]] = (g["started_at"], r["team_id"], r["team_name"])
    out: dict[str, list[Stint]] = {}
    for pid, by_series in seen.items():
        runs: list[Stint] = []
        for sid, (start, team, tname) in sorted(by_series.items(), key=lambda kv: kv[1][0]):
            if not runs or runs[-1].team_id != team:
                runs.append(Stint(pid, team, tname, first=start))
            runs[-1].series.append(sid)
            runs[-1].last = start
            runs[-1].team_name = tname  # most recent name
        out[pid] = runs
    stints.names = names  # type: ignore[attr-defined]
    return out


def moves(min_series: int = MIN_SERIES) -> list[Move]:
    all_stints = stints()
    names = stints.names  # type: ignore[attr-defined]
    found: list[Move] = []
    for pid, runs in all_stints.items():
        for a, b in zip(runs, runs[1:]):
            if len(a.series) >= min_series and len(b.series) >= min_series:
                found.append(Move(pid, names.get(pid, pid), a, b))
    paths: dict[tuple[str, str, str], int] = defaultdict(int)
    for m in found:
        paths[(m.before.team_id, m.after.team_id, m.after.first[:7])] += 1
    for m in found:
        m.group = paths[(m.before.team_id, m.after.team_id, m.after.first[:7])] >= GROUP_SIZE
    return found
