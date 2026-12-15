"""Placeable utility on either side: where a team (or a set of players) sets it up, how often, and when.
Also the Operator: who buys it and where its kills happen.

A "spot" is a cluster of casts of one ability by one agent, within SPOT_RADIUS game units
(the caster's position: GRID gives where the ability was cast from, not where it landed;
for traps, cameras and walls the two are a few metres apart).

Share = rounds with a cast in the spot / rounds the team played that map and side with that agent.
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


SIDES = {"defender": "defense", "attacker": "attack"}


def defense_casts(map_name: str) -> pd.DataFrame:
    return side_casts(map_name, "defender")


def side_casts(map_name: str, side: str = "defender") -> pd.DataFrame:
    """Every placeable-utility cast on one side of one map, with the caster's round context."""
    # The file name carries a fingerprint of PLACEABLE, so editing the list rebuilds the cache.
    tag = hashlib.sha1(repr(sorted(PLACEABLE.items())).encode()).hexdigest()[:8]
    path = habits._derived_path(f"{SIDES[side]}_casts_{map_name}_{tag}")
    if not path.exists():
        pairs = ", ".join(f"('{a}', '{b}')" for a, abil in PLACEABLE.items() for b in abil)
        q = f"""
        select pr.series_id, pr.game_id, pr.round, pr.player_id, pr.team_id, pr.agent,
               c.ability, c.t, c.x, c.y
          from {habits._src('casts')} c
          join read_parquet('{habits._derived_path('player_rounds').as_posix()}') pr
               using (series_id, game_id, round, player_id)
         where pr.map = '{map_name}' and pr.side = '{side}' and c.quality = 'ok'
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
          exclude_team: str | None = None, exclude_players: list[str] | None = None, side: str = "defender",
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Casts and rounds on one side for a team, a set of players on any team, or the whole league, in a date window.

    The exclude_* arguments keep the subject out of the league reference it is compared with."""
    pr = habits.player_rounds()
    pr = pr[(pr["map"] == map_name) & (pr.side == side) & (pr.agent != "")]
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
    casts = side_casts(map_name, side).merge(pr[keys], on=keys)
    casts.attrs["map"] = map_name
    casts.attrs["side"] = side
    return casts, pr


# --- Operator -------------------------------------------------------------------------------

OP_RADIUS = 400          # 4 m: Operator kill positions closer than this form one spot
OP_MIN_KILLS = 3         # kills (in at least 2 rounds) before a position is listed
OP_MIN_HOLDS = 2         # rounds with an Operator before a player is listed as holding it
OP_ANGLE_KILLS = 2       # kills (in 2 or more rounds) from one named location into another before an angle is listed
OP_BANDS = [(-1e9, 20, "0-20 s"), (20, 40, "20-40 s"), (40, 1e9, "40 s+")]


def operator_kills(map_name: str) -> pd.DataFrame:
    """Every Operator kill on one map, with the killer's round context. Positions are read at the kill itself.
    vx, vy: the victim's position at the kill (when measured then), so the angle held can be read;
    opening: the kill was the first of the round."""
    path = habits._derived_path(f"operator_kills_v2_{map_name}")
    if not path.exists():
        q = f"""
        with k as (
          select *, t = min(t) over (partition by series_id, game_id, round) as opening
            from {habits._src('kills')}
        )
        select pr.series_id, pr.game_id, pr.round, pr.player_id, pr.team_id, pr.side, pr.agent,
               k.t, k.killer_x as x, k.killer_y as y,
               case when k.victim_lag = 0 then k.victim_x end as vx,
               case when k.victim_lag = 0 then k.victim_y end as vy,
               coalesce(k.opening, false) as opening
          from k
          join read_parquet('{habits._derived_path('player_rounds').as_posix()}') pr
               on pr.series_id = k.series_id and pr.game_id = k.game_id and pr.round = k.round
              and pr.player_id = k.killer_id
         where pr.map = '{map_name}' and k.weapon = 'operator' and k.killer_lag = 0 and k.killer_x is not null
        """
        habits._con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


def clock(seconds: float) -> str:
    """Round time as m:ss."""
    s = max(int(round(seconds)), 0)
    return f"{s // 60}:{s % 60:02d}"


@dataclass
class OpSpot:
    x: float
    y: float
    kills: int
    rounds: int
    callout: str
    near: str
    players: list[str]
    bands: dict[str, float]

    @property
    def timing(self) -> tuple[str, float]:
        return max(self.bands.items(), key=lambda kv: kv[1])


@dataclass
class OpAngle:
    """Operator kills grouped by where the shooter stood and where the victim was: the angle held."""
    frm: str             # named location of the shooter
    to: str              # named location of the victims
    kills: int
    rounds: int
    opening: int         # kills that were the first of the round
    t_med: float         # median round time of the kills, seconds after the buy phase
    players: list[str]
    x: float             # the shooter's named location (its reference point, not a recorded position)
    y: float
    vx: float            # the victims' named location
    vy: float


@dataclass
class OpProfile:
    holders: list[dict]          # per player: name, agents, rounds with Operator, rounds, kills
    spots: list[OpSpot]
    league_share: float          # share of player-rounds with an Operator in the league, same map and side
    rounds: int                  # rounds in scope
    angles: list[OpAngle] = field(default_factory=list)
    league_opening: float = float("nan")  # share of Operator kills, league, same map and side, that open the round


def operator_profile(pr: pd.DataFrame, map_name: str, side: str, league_pr: pd.DataFrame | None = None,
                     top: int = 5) -> OpProfile:
    """Who holds the Operator at the end of the buy phase, and where its kills happen (aggregates only)."""
    from sklearn.cluster import DBSCAN

    names = player_names()
    keys = ["series_id", "game_id", "round", "player_id"]
    kills = operator_kills(map_name)
    kills = kills[kills.side == side].merge(pr[keys], on=keys)
    holders = []
    for pid, g in pr.groupby("player_id"):
        n_op = int((g["primary"] == "operator").sum())
        if n_op < OP_MIN_HOLDS:
            continue
        ops = g[g["primary"] == "operator"]
        mine = kills[kills.player_id == pid]
        holders.append({"name": str(names.get(pid, pid)), "agents": ops.agent.value_counts().index[:2].tolist(),
                        "op_rounds": n_op, "rounds": len(g), "kills": len(mine),
                        "opening": int(mine["opening"].sum()) if "opening" in mine else 0,
                        "t_med": float(mine.t.median()) if len(mine) and "t" in mine else float("nan")})
    holders.sort(key=lambda h: (-h["op_rounds"], -h["kills"]))
    out = []
    if len(kills) >= OP_MIN_KILLS:
        labels = DBSCAN(eps=OP_RADIUS, min_samples=OP_MIN_KILLS).fit_predict(kills[["x", "y"]].to_numpy())
        for lab in set(labels) - {-1}:
            c = kills[labels == lab]
            r = c.drop_duplicates(["series_id", "game_id", "round"])
            if len(r) < 2:
                continue
            x, y = float(c.x.median()), float(c.y.median())
            out.append(OpSpot(
                x=x, y=y, kills=len(c), rounds=len(r), callout=maps.callout(map_name, x, y),
                near=maps.callout(map_name, x, y, toward=True),
                players=[str(names.get(p, p)) for p in c.player_id.value_counts().index[:2]],
                bands={name: float(((c.t >= lo) & (c.t < hi)).mean()) for lo, hi, name in OP_BANDS},
            ))
    out.sort(key=lambda o: -o.kills)
    league = league_pr if league_pr is not None else pr
    return OpProfile(holders=holders[:top], spots=out[:4],
                     league_share=float((league["primary"] == "operator").mean()) if len(league) else 0.0,
                     rounds=len(pr.drop_duplicates(["series_id", "game_id", "round"])),
                     angles=operator_angles(kills, map_name, names), league_opening=_league_opening(map_name, side))


def _league_opening(map_name: str, side: str) -> float:
    k = operator_kills(map_name)
    k = k[k.side == side] if "side" in k else k
    return float(k["opening"].mean()) if "opening" in k and len(k) else float("nan")


def operator_angles(kills: pd.DataFrame, map_name: str, names: dict[str, str], top: int = 4) -> list[OpAngle]:
    """Operator kills grouped by (shooter location, victim location), kept when there are at least OP_ANGLE_KILLS
    kills in 2 or more rounds. Only kills with the victim's position measured at the kill count. The angle is
    drawn between the two named locations, so no recorded position is shown."""
    if "vx" not in kills or not len(kills):
        return []
    k = kills.dropna(subset=["vx", "vy"])
    if len(k) < OP_ANGLE_KILLS:
        return []
    k = k.assign(frm=[maps.callout(map_name, x, y) for x, y in zip(k.x, k.y)],
                 to=[maps.callout(map_name, x, y) for x, y in zip(k.vx, k.vy)])
    where = {c["name"]: (float(c["x"]), float(c["y"])) for c in maps.callouts(map_name)}
    out = []
    for (frm, to), g in k.groupby(["frm", "to"]):
        rounds = len(g.drop_duplicates(["series_id", "game_id", "round"]))
        if len(g) < OP_ANGLE_KILLS or rounds < 2:
            continue
        (x, y), (vx, vy) = where.get(frm, (np.nan, np.nan)), where.get(to, (np.nan, np.nan))
        out.append(OpAngle(
            frm=frm, to=to, kills=len(g), rounds=rounds,
            opening=int(g["opening"].sum()) if "opening" in g else 0, t_med=float(g.t.median()),
            players=[str(names.get(p, p)) for p in g.player_id.value_counts().index[:2]],
            x=x, y=y, vx=vx, vy=vy,
        ))
    out.sort(key=lambda a: (-a.kills, -a.opening))
    return out[:top]
