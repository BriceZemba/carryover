"""Player habits measured from the cache, and a before/after comparison for one move.

Habits (see docs/EVAL_PLAN.md):
  H1 main role          share of rounds on each role
  H2 agent pool         share of rounds on each agent
  H3 defensive contact  on defense, the zone where the player first deals or takes
                        damage in the round, per map (positions measured at that
                        event only)
  H5 Operator           share of rounds the player ends the buy phase holding one
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from . import config
from .moves import ROLES, Move

ZONES_PER_MAP = 6          # defensive contact zones, fitted per map on the whole league
SETUP_ZONES_PER_MAP = 12   # buy-phase utility zones on defense, per map
MIN_ROUNDS = 20            # below this, a habit is shown as "insufficient evidence"
MIN_MAP_ROUNDS = 8         # per map, for H3
SITE_RADIUS_CM = 1500      # a zone within 15 m of a plant site is named after it
DERIVED = "derived"


def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def _src(table: str) -> str:
    return f"read_parquet('{(config.CACHE_DIR / table).as_posix()}/*.parquet', union_by_name=true)"


def _derived_path(name: str):
    folder = config.CACHE_DIR / DERIVED
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.parquet"


@lru_cache(maxsize=1)
def player_rounds() -> pd.DataFrame:
    path = _derived_path("player_rounds")
    if not path.exists():
        cols = 'series_id, game_id, map, round, player_id, team_id, side, agent, "primary"'
        _con().sql(f"select {cols} from {_src('player_rounds')}").df().to_parquet(path, index=False)
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def first_contacts() -> pd.DataFrame:
    """Where each player first deals or takes damage in each round (measured positions only)."""
    path = _derived_path("first_contacts")
    if not path.exists():
        q = f"""
        with a as (select * from {_src('actions')} where kind = 'damage' and t >= 0),
        ev as (
            select series_id, game_id, round, t, actor_id as player_id, actor_x as x, actor_y as y
              from a where actor_lag = 0
            union all
            select series_id, game_id, round, t, target_id, target_x, target_y
              from a where target_lag = 0),
        f as (select series_id, game_id, round, player_id,
                     min(t) as t, arg_min(x, t) as x, arg_min(y, t) as y
                from ev group by all)
        select f.*, pr.map, pr.side, pr.team_id, pr.agent
          from f join {_src('player_rounds')} pr using (series_id, game_id, round, player_id)
        """
        _con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def setups() -> pd.DataFrame:
    """Utility placed during the buy phase on defense (caster position from the 5 Hz supplement)."""
    path = _derived_path("setups")
    if not path.exists():
        q = f"""
        select c.series_id, c.game_id, c.round, c.player_id, c.ability, c.t, c.x, c.y,
               pr.map, pr.side, pr.team_id, pr.agent
          from {_src('casts')} c join {_src('player_rounds')} pr
               using (series_id, game_id, round, player_id)
         where c.t < 0 and pr.side = 'defender' and c.quality = 'ok'
        """
        _con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


def _fit_setup_zones() -> dict[str, list]:
    from sklearn.cluster import KMeans

    zones = {}
    for m, g in setups().dropna(subset=["x", "y"]).groupby("map"):
        km = KMeans(n_clusters=SETUP_ZONES_PER_MAP, n_init=10, random_state=0).fit(g[["x", "y"]].to_numpy())
        zones[m] = km.cluster_centers_.tolist()
    return zones


def _fit_plant_sites() -> dict[str, list]:
    from sklearn.cluster import KMeans

    q = f"""
    select g.map, a.actor_x as x, a.actor_y as y
      from {_src('actions')} a join {_src('games')} g using (series_id, game_id)
     where a.kind = 'plant' and a.actor_lag = 0
    """
    df = _con().sql(q).df()
    sites = {}
    for m, g in df.groupby("map"):
        k = 3 if m in ("haven", "lotus") else 2
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(g[["x", "y"]].to_numpy())
        # Order sites by plant count so the labels are stable from run to run.
        order = np.argsort(-np.bincount(km.labels_))
        sites[m] = km.cluster_centers_[order].tolist()
    return sites


def _fit_defense_zones() -> dict[str, list]:
    from sklearn.cluster import KMeans

    fc = first_contacts()
    d = fc[fc.side == "defender"].dropna(subset=["x", "y"])
    zones = {}
    for m, g in d.groupby("map"):
        km = KMeans(n_clusters=ZONES_PER_MAP, n_init=10, random_state=0).fit(g[["x", "y"]].to_numpy())
        zones[m] = km.cluster_centers_.tolist()
    return zones


@lru_cache(maxsize=1)
def geometry() -> dict:
    """League-wide plant sites and defensive zones per map, fitted once and kept in the cache."""
    path = config.CACHE_DIR / DERIVED / "geometry.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    geo = {
        "plant_sites": _fit_plant_sites(),
        "defense_zones": _fit_defense_zones(),
        "setup_zones": _fit_setup_zones(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(geo), encoding="utf-8")
    return geo


def plant_sites() -> dict[str, np.ndarray]:
    return {m: np.array(c) for m, c in geometry()["plant_sites"].items()}


@lru_cache(maxsize=None)
def defense_zones(map_name: str) -> np.ndarray:
    """Zone centres for defensive first contacts on one map, fitted on the whole league."""
    return np.array(geometry()["defense_zones"][map_name])


def zone_label(map_name: str, zone: int) -> str:
    from . import maps

    centre = defense_zones(map_name)[zone]
    if maps.known(map_name):
        return f"near {maps.callout(map_name, float(centre[0]), float(centre[1]))}"
    sites = plant_sites().get(map_name)
    if sites is None:
        return f"zone {zone + 1}"
    d = np.hypot(*(sites - centre).T)
    near = int(np.argmin(d))
    where = f"at plant site {near + 1}" if d[near] < SITE_RADIUS_CM else f"{d[near] / 100:.0f} m from plant site {near + 1}"
    return f"zone {zone + 1} ({where})"


def assign_setup_zone(map_name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = np.array(geometry()["setup_zones"][map_name])
    return np.argmin(np.hypot(x[:, None] - c[None, :, 0], y[:, None] - c[None, :, 1]), axis=1)


def assign_zone(map_name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = defense_zones(map_name)
    return np.argmin(np.hypot(x[:, None] - c[None, :, 0], y[:, None] - c[None, :, 1]), axis=1)


# --- habits for one stint ------------------------------------------------------------

@dataclass
class Habit:
    name: str
    value: str             # most frequent category, readable
    share: float           # its share
    n: int                 # rounds behind it
    detail: dict           # full distribution (category -> share)

    @property
    def enough(self) -> bool:
        return self.n >= MIN_ROUNDS


def _distribution(values: pd.Series) -> tuple[str, float, int, dict]:
    counts = Counter(values.dropna())
    n = sum(counts.values())
    if n == 0:
        return "-", 0.0, 0, {}
    top, k = counts.most_common(1)[0]
    return top, k / n, n, {c: v / n for c, v in counts.most_common()}


def stint_habits(player_id: str, series: list[str]) -> dict[str, Habit]:
    pr = player_rounds()
    mine = pr[(pr.player_id == player_id) & pr.series_id.isin(series)]
    out: dict[str, Habit] = {}

    role = mine.agent.map(lambda a: ROLES.get(a, "unknown"))
    out["H1 main role"] = Habit("H1 main role", *_distribution(role))
    out["H2 main agent"] = Habit("H2 main agent", *_distribution(mine.agent))
    ops = (mine.primary == "operator").map({True: "Operator", False: "no Operator"})
    out["H5 Operator"] = Habit("H5 Operator", *_distribution(ops))

    fc = first_contacts()
    d = fc[(fc.player_id == player_id) & fc.series_id.isin(series) & (fc.side == "defender")].dropna(subset=["x"])
    for m, g in d.groupby("map"):
        zones = assign_zone(m, g.x.to_numpy(), g.y.to_numpy())
        top, share, n, dist = _distribution(pd.Series(zones))
        label = zone_label(m, int(top)) if n else "-"
        out[f"H3 defense on {m}"] = Habit(f"H3 defense on {m}", label, share, n, dist)
    return out


def league_prior(map_name: str, role: str) -> tuple[str, float]:
    """What a coach would guess without scouting: the role's most common defensive zone on that map."""
    fc = first_contacts()
    g = fc[(fc["map"] == map_name) & (fc.side == "defender")].dropna(subset=["x"])
    g = g[g.agent.map(lambda a: ROLES.get(a, "unknown")) == role]
    if g.empty:
        return "-", 0.0
    zones = assign_zone(map_name, g.x.to_numpy(), g.y.to_numpy())
    top, share, _, _ = _distribution(pd.Series(zones))
    return zone_label(map_name, int(top)), share


@dataclass
class Comparison:
    habit: str
    before: Habit | None
    after: Habit | None
    verdict: str           # held / changed / insufficient evidence / not comparable


def compare(move: Move) -> list[Comparison]:
    before = stint_habits(move.player_id, move.before.series)
    after = stint_habits(move.player_id, move.after.series)
    role_changed = (
        "H1 main role" in before and "H1 main role" in after
        and before["H1 main role"].value != after["H1 main role"].value
    )
    rows = []
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name), after.get(name)
        if b is None or a is None:
            verdict = "not comparable (only on one side)"
        else:
            need = MIN_MAP_ROUNDS if name.startswith("H3") else MIN_ROUNDS
            if b.n < need or a.n < need:
                verdict = "insufficient evidence"
            elif name.startswith("H3") and role_changed:
                verdict = "not comparable (role changed)"
            elif b.value == a.value:
                verdict = "held"
            else:
                verdict = "changed"
        rows.append(Comparison(name, b, a, verdict))
    return rows
