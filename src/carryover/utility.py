"""Placeable utility on defense: where a team (or a set of players) sets it up, how often, and when.

A "spot" is a cluster of casts of one ability by one agent, within SPOT_RADIUS game units
(the caster's position: GRID gives where the ability was cast from, not where it landed;
for traps, cameras and walls the two are a few metres apart).

Share = rounds with a cast in the spot / defense rounds the team played that map with that agent.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, habits, maps

# Utility placed at or near the caster, so the caster's position (all GRID records) is where it sits.
# Left out on purpose: utility thrown or sent far from the caster (Viper's Poison Cloud, Deadlock's GravNet,
# Sage's Slow Orb, Astra's stars placed from Astral Form) and Vyse's Arc Rose (its pick-ups show up as late
# casts in spawn). Showing those at the caster's position would point a coach at the wrong place.
PLACEABLE = {
    "cypher": ("trapwire", "spycam", "cyber-cage"),
    "killjoy": ("alarmbot", "turret", "nanoswarm"),
    "vyse": ("razorvine", "shear"),
    "chamber": ("trademark",),
    "deadlock": ("sonic-sensor", "barrier-mesh"),
    "veto": ("crosscut", "chokehold", "interceptor"),
    "sage": ("barrier-orb",),
    "viper": ("toxic-screen",),
}
# Three families, so the map needs only three colours (identity is also carried by numbered spots).
FAMILY = {
    **dict.fromkeys(("trapwire", "alarmbot", "razorvine", "trademark", "sonic-sensor", "crosscut", "nanoswarm"),
                    "Trap or alarm"),
    **dict.fromkeys(("spycam", "turret", "interceptor"), "Camera, turret or device"),
    **dict.fromkeys(("toxic-screen", "cyber-cage", "barrier-mesh", "barrier-orb", "shear", "chokehold"),
                    "Wall, smoke or slow"),
}
FAMILIES = ("Trap or alarm", "Camera, turret or device", "Wall, smoke or slow")
SPOT_RADIUS = 300      # game units (3 m)
MIN_SPOT_ROUNDS = 3
TIME_BANDS = [(-1e9, 0, "Buy phase"), (0, 20, "0-20 s"), (20, 40, "20-40 s"), (40, 1e9, "40 s+")]
PHRASE = {"Buy phase": "before the round starts", "0-20 s": "in the first 20 s", "20-40 s": "between 20 and 40 s",
          "40 s+": "after 40 s"}


def _names(kind: str) -> dict[str, str]:
    df = pd.read_csv(config.META_DIR / f"{kind}s.csv", dtype=str)
    df = df[df.title == "val"]
    return dict(zip(df[f"{kind}_id"], df.name))


def series_counts(kind: str) -> dict[str, int]:
    """Series played per player or per team (ids of the two kinds can collide, so they are kept apart)."""
    df = pd.read_csv(config.META_DIR / f"{kind}s.csv", dtype=str)
    df = df[df.title == "val"]
    return dict(zip(df[f"{kind}_id"], df.series_count.astype(int)))


def player_names() -> dict[str, str]:
    return _names("player")


def team_names() -> dict[str, str]:
    return _names("team")


def series_dates() -> dict[str, str]:
    g = pd.read_csv(config.META_DIR / "games.csv", dtype=str)
    return g[g.title == "val"].groupby("series_id").started_at.min().str[:10].to_dict()


def defense_casts(map_name: str) -> pd.DataFrame:
    """Every placeable-utility cast on defense on one map, with the caster's round context."""
    # The file name carries a fingerprint of PLACEABLE, so editing the list rebuilds the cache.
    tag = hashlib.sha1(repr(sorted(PLACEABLE.items())).encode()).hexdigest()[:8]
    path = habits._derived_path(f"defense_casts_{map_name}_{tag}")
    if not path.exists():
        pairs = ", ".join(f"('{a}', '{b}')" for a, abil in PLACEABLE.items() for b in abil)
        q = f"""
        select pr.series_id, pr.game_id, pr.round, pr.player_id, pr.team_id, pr.agent,
               c.ability, c.t, c.x, c.y
          from {habits._src('casts')} c
          join read_parquet('{habits._derived_path('player_rounds').as_posix()}') pr
               using (series_id, game_id, round, player_id)
         where pr.map = '{map_name}' and pr.side = 'defender' and c.quality = 'ok'
           and (pr.agent, c.ability) in (select * from (values {pairs}))
        """
        habits._con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


@dataclass
class Spot:
    agent: str
    ability: str
    x: float
    y: float
    rounds: int
    of_rounds: int
    callout: str
    players: list[str]
    bands: dict[str, float]
    series: int
    points: np.ndarray = field(repr=False)
    near: str = ""  # nearest callout and the next one, e.g. "C Site, toward C Cubby"

    @property
    def family(self) -> str:
        return FAMILY.get(self.ability, "Wall, smoke or slow")

    @property
    def label(self) -> str:
        return self.ability.replace("-", " ").title()

    @property
    def share(self) -> float:
        return self.rounds / self.of_rounds

    @property
    def timing(self) -> tuple[str, float]:
        """The time band holding most of the casts, and its share."""
        return max(self.bands.items(), key=lambda kv: kv[1])

    def sentence(self) -> str:
        band, frac = self.timing
        who = " / ".join(self.players)
        return (
            f"{self.label} ({self.agent.title()}, {who}) at {self.callout}: "
            f"{self.rounds}/{self.of_rounds} rounds ({self.share:.0%}), {frac:.0%} {PHRASE[band]}"
        )


def spots(casts: pd.DataFrame, rounds: pd.DataFrame, min_rounds: int = MIN_SPOT_ROUNDS) -> list[Spot]:
    """Cluster casts into spots per (agent, ability).

    casts:  defense casts in scope (one map, as returned by scope())
    rounds: the defense player-rounds in scope (series_id, game_id, round, player_id, agent), the denominator
    """
    from sklearn.cluster import DBSCAN

    names = player_names()
    map_name = casts.attrs["map"]
    out = []
    agent_rounds = rounds.groupby("agent")[["series_id", "game_id", "round"]].apply(
        lambda g: len(g.drop_duplicates())
    )
    for (agent, ability), g in casts.groupby(["agent", "ability"]):
        if len(g) < min_rounds:
            continue
        labels = DBSCAN(eps=SPOT_RADIUS, min_samples=min_rounds).fit_predict(g[["x", "y"]].to_numpy())
        for lab in set(labels) - {-1}:
            c = g[labels == lab]
            r = c.drop_duplicates(["series_id", "game_id", "round"])
            if len(r) < min_rounds:
                continue
            x, y = float(c.x.median()), float(c.y.median())
            bands = {name: float(((c.t >= lo) & (c.t < hi)).mean()) for lo, hi, name in TIME_BANDS}
            top_players = c.player_id.value_counts().index[:2]
            out.append(Spot(
                agent=agent, ability=ability, x=x, y=y, rounds=len(r), of_rounds=int(agent_rounds.get(agent, len(r))),
                callout=maps.callout(map_name, x, y), near=maps.callout(map_name, x, y, toward=True),
                players=[names.get(p, p) for p in top_players], bands=bands,
                series=r.series_id.nunique(), points=c[["x", "y"]].to_numpy(),
            ))
    return sorted(out, key=lambda s: (-s.share, -s.rounds))


def scope(map_name: str, team_id: str | None = None, players: list[str] | None = None,
          before: str | None = None, after: str | None = None, agents: set[str] | None = None,
          exclude_team: str | None = None, exclude_players: list[str] | None = None,
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Casts and defense rounds for a team, a set of players on any team, or the whole league, in a date window.

    The exclude_* arguments keep the subject out of the league reference it is compared with."""
    pr = habits.player_rounds()
    pr = pr[(pr["map"] == map_name) & (pr.side == "defender")]
    dates = series_dates()
    pr = pr.assign(date=pr.series_id.map(dates))
    if team_id:
        pr = pr[pr.team_id == team_id]
    if players:
        pr = pr[pr.player_id.isin(players)]
    if agents:
        pr = pr[pr.agent.isin(agents)]
    if exclude_team:
        pr = pr[pr.team_id != exclude_team]
    if exclude_players:
        pr = pr[~pr.player_id.isin(exclude_players)]
    if before:
        pr = pr[pr.date < before]
    if after:
        pr = pr[pr.date >= after]
    keys = ["series_id", "game_id", "round", "player_id"]
    casts = defense_casts(map_name).merge(pr[keys], on=keys)
    casts.attrs["map"] = map_name
    return casts, pr
