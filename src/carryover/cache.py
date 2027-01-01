"""Build the local cache: one pass over every VALORANT series, a few compact tables out.

Tables (Parquet, one file per series in CACHE_DIR/<table>/, git-ignored, never published):
  games         one row per map played
  rounds        one row per round: timings, which team attacked, who won
  player_rounds one row per player per round, at the end of the buy phase:
                agent, side, position, credits, loadout, weapons
  samples       player positions at fixed times after the buy phase ends
  kills         one row per kill, with both positions and the weapon
  actions       one row per ability use, damage, plant or defuse, with the
                positions measured at that moment (t is empty during the buy
                phase; buy-phase setup casts are in the casts table)
  plant_positions one row per living, positioned player at the plant and
                ten seconds later; positions are published only as aggregates
  casts         one row per ability cast from the official supplement,
                with caster position and time relative to the round

Usage:  python -m carryover.cache [--limit N] [--workers N] [--series ID ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from bisect import bisect_right
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from . import config
from .feeds import read_jsonl_zst

# Seconds after the end of the buy phase at which every living player's position is sampled.
SAMPLE_TIMES = (5, 10, 15, 20, 30, 45)
POSTPLANT_T = 10  # seconds after a plant for the second living-player position snapshot

PRIMARY_WEAPONS = (
    "operator", "outlaw", "marshal", "vandal", "phantom", "guardian", "bulldog",
    "odin", "ares", "judge", "bucky", "spectre", "stinger",
)
SIDEARMS = ("sheriff", "ghost", "frenzy", "shorty", "bandit", "classic")
SHIELDS = ("heavyshield", "regenshield", "lightshield")

# Events whose own state carries every player's position at that moment
# (median error 0.8 m against the 5 Hz supplement).
ACTION_EVENTS = {
    "player-used-ability": "ability",
    "player-damaged-player": "damage",
    "player-completed-plantBomb": "plant",
    "player-completed-defuseBomb": "defuse",
}


def _ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _first(items: Iterable[str], ranked: tuple[str, ...]) -> str | None:
    present = set(items)
    return next((w for w in ranked if w in present), None)


def _round_number(game: dict) -> int | None:
    segments = game.get("segments") or []
    if not segments:
        return None
    seg_id = segments[-1].get("id") or ""
    return int(seg_id.split("-")[1]) if seg_id.startswith("round-") else None


def _players(game: dict) -> Iterable[tuple[dict, dict]]:
    for team in game.get("teams") or []:
        for player in team.get("players") or []:
            yield team, player


class _SeriesParser:
    def __init__(self, series_id: str):
        self.series_id = series_id
        self.games: list[dict] = []
        self.rounds: list[dict] = []
        self.player_rounds: list[dict] = []
        self.samples: list[dict] = []
        self.kills: list[dict] = []
        self.actions: list[dict] = []
        self.plant_positions: list[dict] = []
        self.game_id: str | None = None
        self.map: str | None = None
        self.round: dict | None = None
        self.last_pos: dict[str, tuple[float, float, float]] = {}
        self.alive: dict[str, bool] = {}
        self.pending_samples: list[int] = []
        self.pending_plant_snapshots: list[float] = []
        self.rolled_back: set[str | None] = set()

    # --- round lifecycle -------------------------------------------------
    def _start_round(self, game: dict, t: float) -> None:
        self._close_round(None)
        self.round = {
            "series_id": self.series_id,
            "game_id": self.game_id,
            "map": self.map,
            "round": _round_number(game),
            "start_ts": t,
            "freeze_end_ts": None,
            "end_ts": None,
            "attacker_team": None,
            "defender_team": None,
            "winner_team": None,
        }
        self.alive = {}

    def _close_round(self, t: float | None) -> None:
        if self.round is None:
            return
        if t is not None:
            self.round["end_ts"] = t
        self.rounds.append(self.round)
        self.round = None
        self.pending_samples = []
        self.pending_plant_snapshots = []

    def _freeze_end(self, game: dict, t: float) -> None:
        if self.round is None:
            self._start_round(game, t)
        r = self.round
        r["freeze_end_ts"] = t
        if r["round"] is None:
            r["round"] = _round_number(game)
        for team in game.get("teams") or []:
            if team.get("side") == "attacker":
                r["attacker_team"] = team["id"]
            elif team.get("side") == "defender":
                r["defender_team"] = team["id"]
        for team, p in _players(game):
            items = [i["id"] for i in (p.get("inventory") or {}).get("items") or []]
            pos = p.get("position") or {}
            character = p.get("character") or {}
            self.alive[p["id"]] = bool(p.get("alive", True))
            self.player_rounds.append({
                "series_id": self.series_id,
                "game_id": self.game_id,
                "map": self.map,
                "round": r["round"],
                "round_start_ts": r["start_ts"],
                "player_id": p["id"],
                "player_name": p.get("name"),
                "team_id": team["id"],
                "side": team.get("side"),
                "agent": character.get("id"),
                "x": pos.get("x"),
                "y": pos.get("y"),
                "money": p.get("money"),
                "loadout_value": p.get("loadoutValue"),
                "primary": _first(items, PRIMARY_WEAPONS),
                "sidearm": _first(items, SIDEARMS),
                "shield": _first(items, SHIELDS),
                "has_spike": "spike" in items,
            })
        self.pending_samples = list(SAMPLE_TIMES)

    # --- positions -------------------------------------------------------
    def _update_positions(self, game: dict, t: float) -> None:
        for _, p in _players(game):
            pos = p.get("position")
            if pos and pos.get("x") is not None:
                self.last_pos[p["id"]] = (pos["x"], pos["y"], t)

    def _take_samples(self, t: float) -> None:
        r = self.round
        if r is None or r["freeze_end_ts"] is None:
            return
        elapsed = t - r["freeze_end_ts"]
        while self.pending_samples and elapsed >= self.pending_samples[0]:
            target = self.pending_samples.pop(0)
            for pid, is_alive in self.alive.items():
                if not is_alive or pid not in self.last_pos:
                    continue
                x, y, seen = self.last_pos[pid]
                if seen < r["start_ts"]:  # last seen in an earlier round: no position in this one yet
                    continue
                self.samples.append({
                    "series_id": self.series_id,
                    "game_id": self.game_id,
                    "round": r["round"],
                    "round_start_ts": r["start_ts"],
                    "player_id": pid,
                    "t": target,
                    "x": x,
                    "y": y,
                    # Seconds between the target time and the position used for it.
                    "lag": round(target - (seen - r["freeze_end_ts"]), 3),
                })

    def _plant_position_snapshot(self, dt: int, target: float) -> None:
        r = self.round
        if r is None or r["freeze_end_ts"] is None:
            return
        target_t = round(target - r["freeze_end_ts"], 3)
        for pid, is_alive in self.alive.items():
            if not is_alive or pid not in self.last_pos:
                continue
            x, y, seen = self.last_pos[pid]
            if seen < r["start_ts"]:
                continue
            self.plant_positions.append({
                "series_id": self.series_id,
                "game_id": self.game_id,
                "round": r["round"],
                "round_start_ts": r["start_ts"],
                "player_id": pid,
                "dt": dt,
                "t": target_t,
                "x": x,
                "y": y,
                "lag": round(target - seen, 3),
            })

    def _take_plant_snapshots(self, t: float) -> None:
        pending, self.pending_plant_snapshots = self.pending_plant_snapshots, []
        for target in pending:
            if t >= target:
                self._plant_position_snapshot(POSTPLANT_T, target)
            else:
                self.pending_plant_snapshots.append(target)

    def _measured(self, pid: str | None, t: float) -> tuple:
        """Position of a player and how old it is (0.0 = measured at this event)."""
        if pid not in self.last_pos:
            return None, None, None
        x, y, seen = self.last_pos[pid]
        return x, y, round(t - seen, 3)

    def _record_action(self, etype: str, event: dict, t: float) -> None:
        r = self.round
        if r is None:
            return
        actor = (event.get("actor") or {}).get("id")
        target = event.get("target") or {}
        ax, ay, alag = self._measured(actor, t)
        is_player = target.get("type") == "player"
        tx, ty, tlag = self._measured(target.get("id"), t) if is_player else (None, None, None)
        fe = r["freeze_end_ts"]
        self.actions.append({
            "series_id": self.series_id,
            "game_id": self.game_id,
            "round": r["round"],
            "round_start_ts": r["start_ts"],
            "t": round(t - fe, 3) if fe else None,
            "kind": ACTION_EVENTS[etype],
            "actor_id": actor,
            "actor_x": ax,
            "actor_y": ay,
            "actor_lag": alag,
            "target_id": target.get("id"),
            "target_x": tx,
            "target_y": ty,
            "target_lag": tlag,
        })
        if etype == "player-completed-plantBomb" and r["freeze_end_ts"] is not None:
            self._plant_position_snapshot(0, t)
            self.pending_plant_snapshots.append(t + POSTPLANT_T)

    # --- main loop -------------------------------------------------------
    def feed(self, envelope: dict) -> None:
        t = _ts(envelope["occurredAt"])
        for event in envelope.get("events") or []:
            etype = event.get("type", "")
            state = event.get("seriesState") or {}
            games = state.get("games") or []
            game = games[-1] if games else {}

            if game.get("id") and game["id"] != self.game_id and event.get("includesFullState"):
                self._close_round(None)
                self.game_id = game["id"]
                self.map = (game.get("map") or {}).get("name")
                self.games.append({
                    "series_id": self.series_id,
                    "game_id": self.game_id,
                    "game_seq": len(self.games) + 1,
                    "map": self.map,
                    "started_at": game.get("startedAt"),
                })
            if game and not self.map and game.get("map"):
                self.map = game["map"].get("name")

            # Samples before positions: a snapshot due at an earlier time must not read this event's later position.
            self._take_plant_snapshots(t)
            if game:
                self._take_samples(t)
                self._update_positions(game, t)

            if etype == "series-!started-game":
                self.rolled_back.add((event.get("target") or {}).get("id"))
            elif etype == "game-started-round":
                self._start_round(game, t)
            elif etype == "round-ended-freezetime":
                self._freeze_end(game, t)
            elif etype == "team-won-round" and self.round is not None:
                self.round["winner_team"] = (event.get("actor") or {}).get("id")
            elif etype == "game-ended-round":
                self._take_samples(t)
                self._close_round(t)
            elif etype in ACTION_EVENTS:
                self._record_action(etype, event, t)
            elif etype == "player-killed-player":
                killer = (event.get("actor") or {}).get("id")
                victim = (event.get("target") or {}).get("id")
                kpos = self._measured(killer, t)
                vpos = self._measured(victim, t)
                weapons = (((event.get("actor") or {}).get("stateDelta") or {}).get("series") or {}).get(
                    "weaponKills"
                ) or {}
                r = self.round or {}
                fe = r.get("freeze_end_ts")
                self.kills.append({
                    "series_id": self.series_id,
                    "game_id": self.game_id,
                    "round": r.get("round"),
                    "round_start_ts": r.get("start_ts"),
                    "t": round(t - fe, 3) if fe else None,
                    "killer_id": killer,
                    "victim_id": victim,
                    "killer_x": kpos[0],
                    "killer_y": kpos[1],
                    "victim_x": vpos[0],
                    "victim_y": vpos[1],
                    "killer_lag": kpos[2],
                    "victim_lag": vpos[2],
                    "weapon": next(iter(weapons), None),
                })
                if victim in self.alive:
                    self.alive[victim] = False

    def finish(self) -> None:
        self._close_round(None)


def _assign_casts(series_id: str, rounds: list[dict]) -> list[dict]:
    """Give each cast its round. Casts after the round's end are left out: the supplement logs a burst of them about
    one second after a round ends, almost all on signature abilities being reset, and casts of a voided round would
    otherwise land in the valid round before it."""
    path = config.supplement_path(series_id)
    if not path.exists():
        return []
    by_game: dict[str, list[dict]] = {}
    for r in rounds:
        by_game.setdefault(r["game_id"], []).append(r)
    for rs in by_game.values():
        rs.sort(key=lambda r: r["start_ts"])
    out = []
    for c in read_jsonl_zst(path):
        rs = by_game.get(c.get("game_id")) or []
        t = _ts(c["occurred_at"])
        i = bisect_right([r["start_ts"] for r in rs], t) - 1
        r = rs[i] if i >= 0 else None
        if r and r.get("end_ts") is not None and t > r["end_ts"]:
            continue
        frame = c.get("interpolated") or c.get("frame_before") or c.get("frame_after") or {}
        pos = frame.get("position") or {}
        view = frame.get("view") or {}
        fe = r["freeze_end_ts"] if r else None
        out.append({
            "series_id": series_id,
            "game_id": c.get("game_id"),
            "round": r["round"] if r else None,
            "round_start_ts": r["start_ts"] if r else None,
            # Negative: cast during the buy phase (setup utility).
            "t": round(t - fe, 3) if fe else None,
            "player_id": c.get("player_id"),
            "ability": c.get("ability"),
            "slot": c.get("slot"),
            "x": pos.get("x"),
            "y": pos.get("y"),
            "view_x": view.get("x"),
            "view_y": view.get("y"),
            "quality": c.get("quality"),
        })
    return out


def played_games(series_id: str) -> set[str]:
    """Game ids that were actually played, per the official metadata (rolled-back maps excluded)."""
    with open(config.META_DIR / "games.csv", encoding="utf-8") as f:
        return {r["game_id"] for r in csv.DictReader(f) if r["title"] == "val" and r["series_id"] == series_id}


def parse_series(series_id: str) -> dict[str, list[dict]]:
    parser = _SeriesParser(series_id)
    for envelope in read_jsonl_zst(config.feed_path(series_id)):
        parser.feed(envelope)
    parser.finish()
    keep = played_games(series_id) - parser.rolled_back
    # A round with no winner was voided (e.g. restarted under a new number): it does not count.
    rounds = [
        r for r in parser.rounds
        if r["freeze_end_ts"] is not None and r["winner_team"] is not None and r["game_id"] in keep
    ]
    # A round restarted after a technical pause appears twice: keep only its last attempt.
    last_attempt: dict[tuple, float] = {}
    for r in rounds:
        key = (r["game_id"], r["round"])
        last_attempt[key] = max(last_attempt.get(key, r["start_ts"]), r["start_ts"])
    rounds = [r for r in rounds if last_attempt[(r["game_id"], r["round"])] == r["start_ts"]]
    tables = {
        "games": [g for g in parser.games if g["game_id"] in keep],
        "rounds": rounds,
        "player_rounds": parser.player_rounds,
        "samples": parser.samples,
        "kills": parser.kills,
        "actions": parser.actions,
        "plant_positions": parser.plant_positions,
        "casts": _assign_casts(series_id, rounds),
    }
    for name in ("player_rounds", "samples", "kills", "actions", "plant_positions", "casts"):
        tables[name] = [
            row for row in tables[name]
            if row["game_id"] in keep
            and last_attempt.get((row["game_id"], row["round"])) == row["round_start_ts"]
        ]
    return tables


def all_series_ids() -> list[str]:
    with open(config.VAL_DIR / "series.csv", encoding="utf-8") as f:
        return [row["series_id"] for row in csv.DictReader(f)]


def _build_one(series_id: str) -> dict[str, int]:
    """Parse one series and write its rows to CACHE_DIR/<table>/<series_id>.parquet."""
    import pandas as pd

    counts = {}
    for name, rows in parse_series(series_id).items():
        folder = config.CACHE_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        if rows:
            pd.DataFrame(rows).to_parquet(folder / f"{series_id}.parquet", index=False)
        counts[name] = len(rows)
    return counts


def load(table: str):
    """Read one cached table (all series) as a pandas DataFrame."""
    import pandas as pd

    # Files are read one by one: a column that is empty in one series has no type there.
    files = sorted((config.CACHE_DIR / table).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def build(series_ids: list[str], workers: int) -> dict:
    counts: dict[str, int] = {}
    failures: dict[str, str] = {}
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_build_one, sid): sid for sid in series_ids}
        for n, future in enumerate(as_completed(futures), 1):
            sid = futures[future]
            try:
                for name, k in future.result().items():
                    counts[name] = counts.get(name, 0) + k
            except Exception as exc:  # keep going; report at the end
                failures[sid] = f"{type(exc).__name__}: {exc}"
            if n % 50 == 0 or n == len(series_ids):
                print(f"{n}/{len(series_ids)} series, {time.time() - started:.0f}s", flush=True)

    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "series_requested": len(series_ids),
        "series_failed": failures,
        "rows": counts,
        "seconds": round(time.time() - started, 1),
        "sample_times": SAMPLE_TIMES,
        "postplant_t": POSTPLANT_T,
    }
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (config.CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", nargs="*", help="only these series ids")
    ap.add_argument("--limit", type=int, help="only the first N series")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes; each needs about 1 GB of memory")
    args = ap.parse_args()
    ids = args.series or all_series_ids()
    if args.limit:
        ids = ids[: args.limit]
    manifest = build(ids, args.workers)
    print(json.dumps({k: manifest[k] for k in ("rows", "seconds")}, indent=2))
    if manifest["series_failed"]:
        print(f"{len(manifest['series_failed'])} series failed, see manifest.json")


if __name__ == "__main__":
    main()
