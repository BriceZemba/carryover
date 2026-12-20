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
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, habits, maps

# Utility placed at or near the caster, so the caster's position (all GRID records) is where it sits.
# Left out on purpose: utility thrown or sent far from the caster (Deadlock's GravNet,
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
# Abilities aimed along the caster's view direction. These are shown as a cast spot and an arrow, never a landing.
THROWN = {
    "omen": ("dark-cover", "paranoia"),
    "viper": ("poison-cloud", "snake-bite"),
    "jett": ("cloudburst",),
    "breach": ("flashpoint", "fault-line", "aftershock"),
    "sova": ("recon-bolt", "shock-bolt"),
    "fade": ("haunt", "seize"),
    "kay/o": ("flash-drive", "frag-ment", "zero-point"),
    "skye": ("guiding-light",),
    "phoenix": ("curveball", "hot-hands"),
    "yoru": ("blindside",),
    "brimstone": ("incendiary",),
    "raze": ("paint-shells", "boom-bot"),
    "gekko": ("dizzy",),
}
THROWN_FAMILY = {
    **dict.fromkeys(("dark-cover", "poison-cloud", "cloudburst"), "Smoke or wall"),
    **dict.fromkeys(("paranoia", "flashpoint", "fault-line", "guiding-light", "curveball", "blindside",
                     "flash-drive", "dizzy"), "Flash or stun"),
    **dict.fromkeys(("snake-bite", "aftershock", "shock-bolt", "seize", "frag-ment", "hot-hands",
                     "incendiary", "paint-shells", "boom-bot"), "Damage"),
    **dict.fromkeys(("recon-bolt", "haunt", "zero-point"), "Recon"),
}
THROWN_PLACED = ("razorvine", "nanoswarm", "cyber-cage", "barrier-mesh", "spycam", "chokehold")  # thrown utility placed away from the caster
THROWN_MAX_SPREAD = 45  # degrees: wider aim spread is described without a directional arrow
LINEUP_FAMILIES = ("Smoke or wall", "Flash or stun", "Damage", "Recon")
LINEUP_ANGLE = 20
LINEUP_T = (-40, 25)
LINEUP_MIN_SHARE = 0.25
LINEUP_MAX = 8
TOWARD_MAX = 3000     # game units (30 m)
ARROW_LEN = 1200      # game units (12 m): direction only, long enough to read beside the marker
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
OWN_MAX_LEAGUE = 0.20
ATTACK_TELL = 0.60  # share of rounds with a set-up needed before its plant pattern is a tell
WALL_SAME_M = 15  # Toxic Screens within this many metres can represent the same wall
WALL_SAME_DEG = 20  # Toxic Screen aim directions within this many degrees represent the same wall
WALL_LINES = ("toxic-screen",)  # abilities whose cast position and aim describe a line
OPENING_MIN = 5  # first duels needed before a player is listed
BUY_ECO = 2000  # mean team loadout below this value is an eco round
BUY_FULL = 3900  # mean team loadout at or above this value is a full buy
PISTOL_ROUNDS = (1, 13)  # first round of each half; overtime rounds give every player the same credits, so they are not pistols
BUY_TYPES = ("full", "force", "eco", "pistol")  # order used in report filters and distributions
OUTCOME_MIN = 8  # minimum rounds both with and without a habit before comparing win rates
FORMATION_T = 10  # seconds after the buy phase to sample a defender's position
FORMATION_WINDOW = 5  # seconds either side of FORMATION_T accepted for a formation sample
ROTATION_T = 30  # seconds after the buy phase for the second defense-position sample
OP_TEAM_MIN_ROUNDS = 20  # minimum team-rounds for an Operator league reference
FORMATION_TOP = 4  # distinct defence formations listed in the report
FORMATION_STACK = 3  # defenders on one site required to count a round as stacked
TIME_BANDS = [(-1e9, 0, "Buy phase"), (0, 20, "0-20 s"), (20, 40, "20-40 s"), (40, 1e9, "40 s+")]
PHRASE = {"Buy phase": "before the round starts", "0-20 s": "in the first 20 s", "20-40 s": "between 20 and 40 s",
          "40 s+": "after 40 s"}


def _names(kind: str) -> dict[str, str]:
    # keep_default_na=False: one player's handle is literally "None", which pandas would read as missing
    df = pd.read_csv(config.META_DIR / f"{kind}s.csv", dtype=str, keep_default_na=False)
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


_GAMES: pd.DataFrame | None = None


def games_meta() -> pd.DataFrame:
    """One row per VALORANT game, indexed by game_id: series, map number, date, patch and the two teams."""
    global _GAMES
    if _GAMES is None:
        g = pd.read_csv(config.META_DIR / "games.csv", dtype=str)
        g = g[g.title == "val"].drop_duplicates("game_id").set_index("game_id")
        g["date"] = g.started_at.str[:10]
        _GAMES = g[["series_id", "game_number", "date", "patch", "team1_id", "team1_name", "team2_id", "team2_name"]]
    return _GAMES


def _context(rounds: pd.DataFrame) -> pd.DataFrame:
    """Per (game, player): the player's team, that team's five agents in the game, and the game's patch."""
    gm = games_meta()
    comp = (rounds.drop_duplicates(["game_id", "team_id", "player_id"]).groupby(["game_id", "team_id"]).agent
            .agg(lambda a: "|".join(sorted(set(a)))).rename("comp").reset_index())
    out = rounds[["game_id", "player_id", "team_id"]].drop_duplicates(["game_id", "player_id"]).merge(
        comp, on=["game_id", "team_id"], how="left").rename(columns={"team_id": "own_team"})
    out["patch"] = out.game_id.map(gm.patch).fillna("")
    return out


def _vod(r: pd.DataFrame, top: int = 4) -> list[dict]:
    """The latest games in which a set-up was used, with the round numbers to look up in the footage."""
    gm = games_meta()
    out = []
    for game_id, g in r.groupby("game_id"):
        if game_id not in gm.index:
            continue
        m = gm.loc[game_id]
        team = str(g.own_team.iloc[0]) if "own_team" in g else str(g.team_id.iloc[0]) if "team_id" in g else ""
        vs = m.team2_name if str(m.team1_id) == team else m.team1_name
        out.append({"date": m.date, "map_no": int(m.game_number), "vs": str(vs),
                    "rounds": sorted(int(x) for x in g["round"].unique())})
    out.sort(key=lambda v: (v["date"], v["map_no"]), reverse=True)
    return out[:top]


def buy_type(round_number: int, loadout: float | None) -> str:
    """Classify a team-round by mean freeze-end loadout, with half-start rounds marked pistol."""
    if int(round_number) in PISTOL_ROUNDS:
        return "pistol"
    if loadout is None or pd.isna(loadout):
        return ""
    if loadout < BUY_ECO:
        return "eco"
    return "force" if loadout < BUY_FULL else "full"


@lru_cache(maxsize=8)
def team_rounds(map_name: str) -> pd.DataFrame:
    """One aggregate row per team-round, including freeze-end loadout and round result."""
    q = f"""
        select r.series_id, r.game_id, r.round, p.team_id, p.side,
               avg(try_cast(p.loadout_value as double)) as loadout, r.winner_team
          from {habits._src('rounds')} r
          join {habits._src('player_rounds')} p using (series_id, game_id, round)
         where p.map = ? and r.map = ?
         group by r.series_id, r.game_id, r.round, p.team_id, p.side, r.winner_team
    """
    data = habits._con().execute(q, [map_name, map_name]).df()
    if data.empty:
        return data.assign(buy=pd.Series(dtype=str), won=pd.Series(dtype=bool))
    data["buy"] = [buy_type(r, loadout) for r, loadout in zip(data["round"], data["loadout"])]
    data["won"] = data.team_id.astype(str) == data.winner_team.astype(str)
    return data


def round_context(rounds: pd.DataFrame, map_name: str) -> pd.DataFrame:
    """Add buy type and win result to player-rounds when the source has team-round identity."""
    if rounds.empty or {"buy", "won"}.issubset(rounds.columns):
        return rounds.copy()
    join = ["series_id", "game_id", "round", "team_id", "side"]
    if not set(join).issubset(rounds.columns):
        return rounds.copy()
    team = team_rounds(map_name)
    additions = [c for c in ("buy", "won") if c not in rounds]
    if not additions or team.empty:
        return rounds.copy()
    return rounds.merge(team[join + additions].drop_duplicates(join), on=join, how="left")


@lru_cache(maxsize=16)
def defender_samples(map_name: str, sample_t: int = FORMATION_T) -> pd.DataFrame:
    """One nearest position sample per defender-round, within the formation window after freeze-end."""
    q = f"""
        select series_id, game_id, round, player_id, team_id, side, agent, t, x, y
          from (
            select s.series_id, s.game_id, s.round, s.player_id, pr.team_id, pr.side, pr.agent,
                   s.t, s.x, s.y,
                   row_number() over (partition by s.series_id, s.game_id, s.round, s.player_id
                                      order by abs(s.t - ?) asc, s.t asc) as sample_rank
              from {habits._src('samples')} s
              join {habits._src('player_rounds')} pr using (series_id, game_id, round, player_id)
             where pr.map = ? and pr.side = 'defender' and s.t between ? and ?
               and s.x is not null and s.y is not null
          ) candidates
         where sample_rank = 1
    """
    return habits._con().execute(q, [sample_t, map_name, sample_t - FORMATION_WINDOW,
                                     sample_t + FORMATION_WINDOW]).df()


def zone(callout: str | None) -> str:
    """Reduce a named position to A/B/C/Mid, or other when it is outside those zones."""
    first = str(callout or "").strip().split(" ", 1)[0].casefold()
    return first.title() if first in {"a", "b", "c", "mid"} else "other"


def formation_string(zones: list[str] | tuple[str, ...]) -> str:
    """Compact formation counts ordered by site, mid, then rotating players."""
    counts = pd.Series(["rotating" if value == "other" else value for value in zones]).value_counts()
    names = ("A", "B", "C", "Mid", "rotating")
    return " ".join(f"{name}{int(counts.get(name, 0))}" for name in names if counts.get(name, 0))


def most_site(zones: list[str] | tuple[str, ...]) -> str:
    """The site with the most sampled defenders, or tied when no site has a unique lead."""
    counts = {site: sum(value == site for value in zones) for site in ("A", "B", "C")}
    highest = max(counts.values(), default=0)
    leaders = [site for site, count in counts.items() if count == highest and count > 0]
    return leaders[0] if len(leaders) == 1 else "tied"


def rotations(early: pd.DataFrame, late: pd.DataFrame, rounds: pd.DataFrame, map_name: str) -> dict:
    """Count rounds with a sampled A/B/C site change and the most frequent directed changes."""
    round_keys = ["series_id", "game_id", "round"]
    if "team_id" in rounds and "team_id" in early and "team_id" in late:
        round_keys.append("team_id")
    total = len(rounds.drop_duplicates(round_keys))
    result = {"rounds": 0, "total": total, "moves": []}
    identity = [*round_keys, "player_id"]
    if early.empty or late.empty or not set(identity).issubset(early.columns) or not set(identity).issubset(late.columns):
        return result

    def zoned(samples: pd.DataFrame) -> pd.DataFrame:
        data = samples.copy()
        if "zone" not in data:
            data["zone"] = [zone(maps.callout(map_name, x, y)) for x, y in zip(data.x, data.y)]
        return data[identity + ["zone"]].drop_duplicates(identity)

    changes = zoned(early).rename(columns={"zone": "from"}).merge(
        zoned(late).rename(columns={"zone": "to"}), on=identity, how="inner")
    changes = changes[changes["from"].isin(("A", "B", "C")) & changes["to"].isin(("A", "B", "C"))
                      & (changes["from"] != changes["to"])]
    if changes.empty:
        return result
    result["rounds"] = len(changes[round_keys].drop_duplicates())
    counts = (changes.groupby(["from", "to"]).size().rename("count").reset_index()
              .sort_values(["count", "from", "to"], ascending=[False, True, True]))
    result["moves"] = counts.head(3).to_dict("records")
    return result


def formations(samples: pd.DataFrame, rounds: pd.DataFrame, map_name: str) -> dict:
    """Summarize common sampled defense shapes and rounds with three or more defenders on one site."""
    round_keys = ["series_id", "game_id", "round"]
    if "team_id" in rounds and "team_id" in samples:
        round_keys.append("team_id")
    total = len(rounds.drop_duplicates(round_keys))
    empty = {"total": total, "top": [], "stacked": {"rounds": 0, "won": 0, "total": total}}
    if not total or samples.empty:
        return empty
    data = samples.copy()
    if "zone" not in data:
        data["zone"] = [zone(maps.callout(map_name, x, y)) for x, y in zip(data.x, data.y)]
    counts = []
    for key, group in data.groupby(round_keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        counts.append({**dict(zip(round_keys, key)), "formation": formation_string(group.zone.tolist()),
                       "stacked": any((group.zone == site).sum() >= FORMATION_STACK for site in ("A", "B", "C"))})
    per_round = pd.DataFrame(counts).merge(rounds[round_keys + ["won"]].drop_duplicates(round_keys),
                                           on=round_keys, how="left")
    top = []
    for name, group in per_round.groupby("formation"):
        n = len(group)
        top.append({"formation": name, "rounds": n, "share": n / total,
                    "won": int(group.won.fillna(False).sum())})
    top.sort(key=lambda row: (-row["rounds"], row["formation"]))
    stacked = per_round[per_round.stacked]
    empty["top"] = top[:FORMATION_TOP]
    empty["stacked"] = {"rounds": len(stacked), "won": int(stacked.won.fillna(False).sum()), "total": total}
    return empty


@lru_cache(maxsize=8)
def plant_actions(map_name: str) -> pd.DataFrame:
    """Aggregate plant events with a measured planter location and time after the buy phase."""
    q = f"""
        select a.series_id, a.game_id, a.round, a.t, a.actor_id as player_id,
               a.actor_x as x, a.actor_y as y, pr.team_id, pr.side
          from {habits._src('actions')} a
          join {habits._src('player_rounds')} pr
            on pr.series_id = a.series_id and pr.game_id = a.game_id and pr.round = a.round
           and pr.player_id = a.actor_id
         where pr.map = ? and pr.side = 'attacker' and a.kind = 'plant'
           and a.actor_lag = 0 and a.actor_x is not null and a.actor_y is not null
    """
    return habits._con().execute(q, [map_name]).df()


def site_hits(plants: pd.DataFrame, rounds: pd.DataFrame, map_name: str) -> dict:
    """Summarize plant zones, plant timing, and round outcomes for a team's attack rounds."""
    round_keys = ["series_id", "game_id", "round"]
    if "team_id" in rounds and "team_id" in plants:
        round_keys.append("team_id")
    all_rounds = rounds.drop_duplicates(round_keys).copy()
    placed = plants.dropna(subset=["t", "x", "y"]).sort_values("t").drop_duplicates(round_keys, keep="first").copy()
    if not placed.empty:
        if "zone" not in placed:
            placed["zone"] = [zone(maps.callout(map_name, x, y)) for x, y in zip(placed.x, placed.y)]
        if "buy" in all_rounds:
            placed = placed.merge(all_rounds[round_keys + ["buy"]].drop_duplicates(round_keys),
                                  on=round_keys, how="inner")
    def summarize(scope_rounds: pd.DataFrame, scope_plants: pd.DataFrame) -> dict:
        total = len(scope_rounds)
        result = {"total": total, "sites": [], "without": {"rounds": 0, "won": 0, "share": 0.0}}
        if not total:
            return result
        additions = [column for column in ("won", "buy") if column in scope_rounds and column not in scope_plants]
        used = scope_plants.merge(scope_rounds[round_keys + additions], on=round_keys, how="inner") \
            if not scope_plants.empty else scope_plants.assign(won=pd.Series(dtype=bool))
        sites = []
        for name, group in used.groupby("zone") if not used.empty else []:
            n = len(group)
            sites.append({"zone": name, "plants": n, "share": n / total, "t_med": float(group.t.median()),
                          "won": int(group.won.fillna(False).sum())})
        sites.sort(key=lambda row: (row["zone"] not in ("A", "B", "C", "Mid"), row["zone"]))
        planted_keys = used[round_keys].drop_duplicates() if not used.empty else pd.DataFrame(columns=round_keys)
        no_plant = scope_rounds.merge(planted_keys.assign(_planted=True), on=round_keys, how="left")
        no_plant = no_plant[no_plant["_planted"].isna()]
        result["sites"] = sites
        result["without"] = {"rounds": len(no_plant), "won": int(no_plant.won.fillna(False).sum()),
                              "share": len(no_plant) / total}
        return result

    result = summarize(all_rounds, placed)
    result["by_buy"] = {}
    if "buy" in all_rounds:
        for buy, group in all_rounds.groupby("buy", dropna=False):
            label = str(buy) if pd.notna(buy) else ""
            selected = placed[placed.buy == buy] if "buy" in placed else placed.iloc[0:0]
            result["by_buy"][label] = summarize(group, selected)
    for site in result["sites"]:
        site["by_buy"] = {buy: [next((x["plants"] for x in data["sites"] if x["zone"] == site["zone"]), 0),
                                 data["total"], next((x["won"] for x in data["sites"] if x["zone"] == site["zone"]), 0),
                                 next((x["t_med"] for x in data["sites"] if x["zone"] == site["zone"]), 0)]
                          for buy, data in result["by_buy"].items()}
    result["without"]["by_buy"] = {
        buy: [data["without"]["rounds"], data["total"], data["without"]["won"], 0]
        for buy, data in result["by_buy"].items()
    }
    return result


def round_plants(plants: pd.DataFrame, map_name: str) -> pd.DataFrame:
    """Return one aggregate plant zone per team-round, using no plant for rounds without an action."""
    keys = ["series_id", "game_id", "round"]
    if "team_id" in plants:
        keys.append("team_id")
    columns = [*keys, "plant"]
    if plants.empty or not set(keys + ["t", "x", "y"]).issubset(plants.columns):
        return pd.DataFrame(columns=columns)
    events = plants.dropna(subset=["t", "x", "y"]).sort_values("t", kind="stable").drop_duplicates(keys).copy()
    if "zone" not in events:
        events["zone"] = [zone(maps.callout(map_name, x, y)) for x, y in zip(events.x, events.y)]
    return events[keys + ["zone"]].rename(columns={"zone": "plant"})


def add_plants(rounds: pd.DataFrame, plants: pd.DataFrame) -> pd.DataFrame:
    """Attach one plant zone or the explicit no-plant label to each player-round."""
    if rounds.empty:
        return rounds.copy()
    keys = ["series_id", "game_id", "round"] + (["team_id"] if "team_id" in rounds and "team_id" in plants else [])
    out = rounds.drop(columns=["plant"], errors="ignore").merge(plants, on=keys, how="left")
    out["plant"] = out.plant.fillna("no plant")
    return out


def plant_counts(rounds: pd.DataFrame, used_rounds: pd.DataFrame) -> dict[str, int]:
    """Count plant zones in the distinct rounds represented by a spot or lineup."""
    if rounds.empty or used_rounds.empty or "plant" not in rounds:
        return {}
    keys = ["series_id", "game_id", "round"]
    if "team_id" in rounds and "team_id" in used_rounds:
        keys.append("team_id")
    selected = used_rounds[keys].drop_duplicates().merge(
        rounds[keys + ["plant"]].drop_duplicates(keys), on=keys, how="left")
    return {str(k): int(v) for k, v in selected.plant.fillna("no plant").value_counts().items()}


def plant_tell(counts: dict[str, int]) -> str | None:
    """Return the dominant plant zone only when it holds ATTACK_TELL of the set-up rounds."""
    total = sum(counts.values())
    if not total:
        return None
    zones = {k: v for k, v in counts.items() if k != "no plant"}
    if not zones:
        return None
    name, count = max(zones.items(), key=lambda item: (item[1], item[0]))
    return name if count / total >= ATTACK_TELL else None


def pistol_sequence(team_rounds_mine: pd.DataFrame) -> dict:
    """Summarize pistol results and the next two rounds after each won or lost pistol."""
    keys = ["series_id", "game_id", "team_id"]
    pistols = (team_rounds_mine[team_rounds_mine["round"].isin(PISTOL_ROUNDS)].drop_duplicates(keys + ["round"])
               if not team_rounds_mine.empty else team_rounds_mine)
    result = {"rounds": len(pistols), "won": int(pistols.won.fillna(False).sum()) if "won" in pistols else 0,
              "plants": {}, "formations": {}, "after_won": {"rounds": 0, "buys": {}},
              "after_lost": {"rounds": 0, "buys": {}}}
    if "plant" in pistols:
        result["plants"] = {str(k): int(v) for k, v in pistols.plant.value_counts().items()}
    if "formation" in pistols:
        result["formations"] = {str(k): int(v) for k, v in pistols.formation.dropna().value_counts().items()}
    if "most_site" in pistols:
        result["most_sites"] = {str(k): int(v) for k, v in pistols.most_site.fillna("tied").value_counts().items()}
    else:
        result["most_sites"] = {}
    for pistol in pistols.itertuples(index=False):
        outcome = "after_won" if bool(pistol.won) else "after_lost"
        selector = team_rounds_mine
        for key in keys:
            selector = selector[selector[key] == getattr(pistol, key)]
        follow = selector[selector["round"].isin((int(pistol.round) + 1, int(pistol.round) + 2))]
        state = result[outcome]
        state["rounds"] += len(follow.drop_duplicates("round"))
        if "buy" in follow:
            for buy, group in follow.groupby("buy", dropna=False):
                label = str(buy) if pd.notna(buy) else "unclassified"
                counts = state["buys"].setdefault(label, [0, 0])
                counts[0] += len(group.drop_duplicates("round"))
                counts[1] += int(group.drop_duplicates("round").won.fillna(False).sum())
    return result


def opening_kills(kills: pd.DataFrame) -> pd.DataFrame:
    """Choose one opening kill per round by event time, retaining row order for equal timestamps."""
    keys = ["series_id", "game_id", "round"]
    if kills.empty or not set(keys + ["t"]).issubset(kills.columns):
        return kills.iloc[0:0].copy()
    data = kills.copy().reset_index(drop=True)
    data["_row_order"] = np.arange(len(data))
    data["t"] = pd.to_numeric(data.t, errors="coerce")
    data = data.dropna(subset=["t"]).sort_values([*keys, "t", "_row_order"], kind="stable")
    return data.drop_duplicates(keys, keep="first").drop(columns="_row_order").reset_index(drop=True)


def round_kills(map_name: str) -> pd.DataFrame:
    """Kills with both players' team, side, and agent context for first-duel summaries."""
    q = f"""
        with ordered_kills as (
            select *, row_number() over () as _event_order from {habits._src('kills')}
        )
        select k.series_id, k.game_id, k.round, k.t, k.killer_id, k.victim_id,
               k.killer_x, k.killer_y, k.victim_x, k.victim_y,
               k._event_order,
               killer.team_id as killer_team_id, killer.side as killer_side,
               victim.team_id as victim_team_id, victim.side as victim_side
          from ordered_kills k
          join {habits._src('player_rounds')} killer
            on killer.series_id = k.series_id and killer.game_id = k.game_id
           and killer.round = k.round and killer.player_id = k.killer_id
          join {habits._src('player_rounds')} victim
            on victim.series_id = k.series_id and victim.game_id = k.game_id
           and victim.round = k.round and victim.player_id = k.victim_id
         where killer.map = ? and victim.map = ?
         order by k.series_id, k.game_id, k.round, k._event_order
    """
    return habits._con().execute(q, [map_name, map_name]).df()


def opening_band_league(openings: pd.DataFrame, side: str, exclude_team: str | None = None) -> dict:
    """First-kill time bands for all other teams, as counts and player-round denominator."""
    rows = openings[openings.killer_side == side].copy() if "killer_side" in openings else openings.copy()
    if exclude_team is not None and "killer_team_id" in rows:
        rows = rows[rows.killer_team_id.astype(str) != str(exclude_team)]
    total = len(rows)
    return {name: [int(((rows.t >= lo) & (rows.t < hi)).sum()), total]
            for lo, hi, name in OP_BANDS}


def first_duels(openings: pd.DataFrame, pr: pd.DataFrame, team_round_data: pd.DataFrame,
                map_name: str, names: dict[str, str], side: str) -> dict:
    """Aggregate a team's opening kills, first deaths, callouts, timings and round results by player."""
    if pr.empty:
        return {"players": [], "left_out": 0, "league": {}}
    mine = pr[pr.side == side] if "side" in pr else pr
    if "player_id" not in mine:
        return {"players": [], "left_out": 0, "league": opening_band_league(openings, side)}
    if openings.empty:
        return {"players": [], "left_out": mine.player_id.astype(str).nunique(), "league": {}}
    team_id = str(mine.team_id.iloc[0]) if "team_id" in mine and len(mine) else ""
    keys = ["series_id", "game_id", "round"]
    results = team_round_data[team_round_data.team_id.astype(str) == team_id] if "team_id" in team_round_data else team_round_data
    results = results.drop_duplicates(keys + (["team_id"] if "team_id" in results else []))
    round_won = {(str(row.series_id), str(row.game_id), int(row.round)): bool(row.won)
                 for row in results.itertuples()}
    stats = {}
    report_series = set(pr.series_id.astype(str)) if "series_id" in pr else set()
    for event in openings.itertuples(index=False):
        if report_series and str(event.series_id) not in report_series:
            continue
        for role, player_col, team_col, pos_x, pos_y in (
                ("kills", "killer_id", "killer_team_id", "killer_x", "killer_y"),
                ("deaths", "victim_id", "victim_team_id", "victim_x", "victim_y")):
            side_col = "killer_side" if role == "kills" else "victim_side"
            if str(getattr(event, team_col, "")) != team_id or str(getattr(event, side_col, "")) != side:
                continue
            player_id = str(getattr(event, player_col))
            item = stats.setdefault(player_id, {"kills": [], "deaths": [], "killed_wins": [], "died_wins": [],
                                                "kill_calls": [], "death_calls": []})
            ref = (str(event.series_id), str(event.game_id), int(event.round))
            won = round_won.get(ref, False)
            item[role].append(float(event.t))
            item["killed_wins" if role == "kills" else "died_wins"].append(won)
            if pd.notna(getattr(event, pos_x, np.nan)) and pd.notna(getattr(event, pos_y, np.nan)):
                callout = maps.callout(map_name, getattr(event, pos_x), getattr(event, pos_y))
                item["kill_calls" if role == "kills" else "death_calls"].append(callout)
    all_players = set(mine.player_id.astype(str).unique())
    included = []
    for player_id, value in stats.items():
        kills, deaths = len(value["kills"]), len(value["deaths"])
        duels = kills + deaths
        if duels < OPENING_MIN:
            continue
        def frequent(values):
            return [name for name, _ in pd.Series(values, dtype=str).value_counts().head(2).items()]
        def bands(times):
            total = len(times)
            return {name: [int(sum(lo <= t < hi for t in times)), total]
                    for lo, hi, name in OP_BANDS[:2]}
        kill_wins = sum(value["killed_wins"])
        death_wins = sum(value["died_wins"])
        included.append({"player": player_id, "name": str(names.get(player_id, player_id)), "kills": kills,
                         "deaths": deaths, "duels": duels, "won_duels": kills,
                         "kill_rounds": len(value["killed_wins"]), "kill_round_wins": kill_wins,
                         "death_rounds": len(value["died_wins"]), "death_round_wins": death_wins,
                         "t_med": float(np.median(value["kills"] + value["deaths"])),
                         "kill_calls": frequent(value["kill_calls"]), "death_calls": frequent(value["death_calls"]),
                         "kill_bands": bands(value["kills"]), "death_bands": bands(value["deaths"])})
    included.sort(key=lambda row: (-row["duels"], row["name"].casefold()))
    return {"players": included, "left_out": len(all_players - {row["player"] for row in included}),
            "league": opening_band_league(openings, side, team_id)}


def _round_metrics(agent_rounds: pd.DataFrame, used_rounds: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    """Return spot/agent denominators and with/without wins for available patch and buy contexts."""
    keys = ["series_id", "game_id", "round"]
    if "team_id" in agent_rounds and "team_id" in used_rounds:
        keys.append("team_id")
    agent_rounds = agent_rounds.drop_duplicates(keys).copy()
    used_keys = used_rounds[keys].drop_duplicates().assign(_used=True)
    joined = agent_rounds.merge(used_keys, on=keys, how="left")
    joined["_used"] = joined["_used"].astype("boolean").fillna(False).astype(bool)
    patch_counts, buy_counts, context_counts, outcomes = {}, {}, {}, {}
    if "patch" in joined:
        for value, group in joined.groupby("patch", dropna=False):
            patch_counts[str(value) if pd.notna(value) else ""] = [int(group["_used"].sum()), len(group)]
    if "buy" in joined:
        for value, group in joined.groupby("buy", dropna=False):
            buy_counts[str(value) if pd.notna(value) else ""] = [int(group["_used"].sum()), len(group)]
    dimensions = [name for name in ("patch", "buy") if name in joined]
    if dimensions:
        for values, group in joined.groupby(dimensions, dropna=False):
            values = values if isinstance(values, tuple) else (values,)
            patch = str(values[dimensions.index("patch")]) if "patch" in dimensions else ""
            buy = str(values[dimensions.index("buy")]) if "buy" in dimensions else ""
            context_counts[f"{patch}|{buy}"] = [int(group["_used"].sum()), len(group)]
            if "won" in group:
                with_it = group[group._used]
                without_it = group[~group._used]
                outcomes[f"{patch}|{buy}"] = [int(with_it.won.fillna(False).sum()), len(with_it),
                                               int(without_it.won.fillna(False).sum()), len(without_it)]
    return patch_counts, buy_counts, context_counts, outcomes


def series_dates() -> dict[str, str]:
    g = pd.read_csv(config.META_DIR / "games.csv", dtype=str)
    return g[g.title == "val"].groupby("series_id").started_at.min().str[:10].to_dict()


SIDES = {"defender": "defense", "attacker": "attack"}


def defense_casts(map_name: str) -> pd.DataFrame:
    return side_casts(map_name, "defender")


def side_casts(map_name: str, side: str = "defender") -> pd.DataFrame:
    """Every placeable-utility cast on one side of one map, with the caster's round context."""
    # The file name carries a fingerprint of PLACEABLE, so editing the list rebuilds the cache.
    tag = hashlib.sha1((repr(sorted(PLACEABLE.items())) + "-view-v1").encode()).hexdigest()[:8]
    path = habits._derived_path(f"{SIDES[side]}_casts_{map_name}_{tag}")
    if not path.exists():
        pairs = ", ".join(f"('{a}', '{b}')" for a, abil in PLACEABLE.items() for b in abil)
        q = f"""
        select pr.series_id, pr.game_id, pr.round, pr.player_id, pr.team_id, pr.agent,
               c.ability, c.t, c.x, c.y, c.view_x, c.view_y
          from {habits._src('casts')} c
          join read_parquet('{habits._derived_path('player_rounds').as_posix()}') pr
               using (series_id, game_id, round, player_id)
         where pr.map = '{map_name}' and pr.side = '{side}' and c.quality = 'ok'
           and (pr.agent, c.ability) in (select * from (values {pairs}))
        """
        habits._con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


def thrown_casts(map_name: str, side: str = "defender") -> pd.DataFrame:
    """Every cast of an aimed/thrown ability on one side and map, including the caster's view direction."""
    tag = hashlib.sha1(repr(sorted(THROWN.items())).encode()).hexdigest()[:8]
    path = habits._derived_path(f"{SIDES[side]}_thrown_casts_{map_name}_{tag}")
    if not path.exists():
        pairs = ", ".join(f"('{agent}', '{ability}')" for agent, abilities in THROWN.items() for ability in abilities)
        q = f"""
        select pr.series_id, pr.game_id, pr.round, pr.player_id, pr.team_id, pr.agent,
               c.ability, c.t, c.x, c.y, c.view_x, c.view_y
          from {habits._src('casts')} c
          join read_parquet('{habits._derived_path('player_rounds').as_posix()}') pr
               using (series_id, game_id, round, player_id)
         where pr.map = '{map_name}' and pr.side = '{side}' and c.quality = 'ok'
           and (pr.agent, c.ability) in (select * from (values {pairs}))
        """
        habits._con().sql(q).df().to_parquet(path, index=False)
    return pd.read_parquet(path)


def thrown_scope(map_name: str, rounds: pd.DataFrame, side: str = "defender") -> pd.DataFrame:
    """Filter thrown casts to the already-scoped player-rounds and preserve map context for aggregation."""
    keys = ["series_id", "game_id", "round", "player_id"]
    casts = thrown_casts(map_name, side).merge(rounds[keys], on=keys)
    casts.attrs.update(map=map_name, side=side)
    return casts


@dataclass
class Lineup:
    agent: str
    ability: str
    x: float
    y: float
    angle: float
    rounds: int
    of_rounds: int
    t_med: float
    callout: str
    toward: str
    players: list[str]
    series: int
    vod: list[dict] = field(default_factory=list)
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)), repr=False)
    by_patch: dict[str, list[int]] = field(default_factory=dict)
    by_buy: dict[str, list[int]] = field(default_factory=dict)
    by_context: dict[str, list[int]] = field(default_factory=dict)
    outcome: dict[str, list[int]] = field(default_factory=dict)
    plants: dict[str, int] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return THROWN_FAMILY[self.ability]

    @property
    def label(self) -> str:
        return self.ability.replace("-", " ").title()

    @property
    def share(self) -> float:
        return self.rounds / self.of_rounds if self.of_rounds else 0.0


def angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two directions in degrees."""
    return abs((a - b + 180) % 360 - 180)


def circular_stats(angles: pd.Series | np.ndarray) -> tuple[float | None, float | None]:
    """Circular mean of radian angles and circular standard deviation, in degrees."""
    values = np.asarray(angles, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    sine, cosine = float(np.sin(values).mean()), float(np.cos(values).mean())
    resultant = min(max(float(np.hypot(sine, cosine)), 0.0), 1.0)
    mean = float(np.degrees(np.arctan2(sine, cosine)) % 360) if resultant > 1e-12 else None
    spread = float(np.degrees(np.sqrt(max(0.0, -2 * np.log(max(resultant, 1e-12))))))
    return mean, spread


def aim_toward(map_name: str, x: float, y: float, angle: float) -> str:
    """Return the first callout the view ray enters, up to 30 m from the cast spot."""
    start = maps.callout(map_name, x, y)
    radians = np.radians(angle)
    dx, dy = float(np.cos(radians)), float(np.sin(radians))
    for distance in range(50, TOWARD_MAX + 1, 50):
        name = maps.callout(map_name, x + dx * distance, y + dy * distance)
        if name and name != start:
            return name
    return ""


def lineups(casts: pd.DataFrame, rounds: pd.DataFrame, min_rounds: int = MIN_SPOT_ROUNDS) -> list[Lineup]:
    """Aggregate repeated thrown casts by agent, ability, cast location and aim direction."""
    columns = {"agent", "ability", "series_id", "game_id", "round", "player_id", "x", "y", "view_x", "view_y", "t"}
    if casts.empty or not columns.issubset(casts.columns) or rounds.empty:
        return []

    from sklearn.cluster import DBSCAN

    map_name = casts.attrs["map"]
    keys = ["series_id", "game_id", "round"]
    contextual_rounds = round_context(rounds, map_name)
    if "team_id" in contextual_rounds:
        keys.append("team_id")
    allowed = {(agent, ability) for agent, abilities in THROWN.items() for ability in abilities}
    valid = casts[pd.MultiIndex.from_frame(casts[["agent", "ability"]]).isin(allowed)].copy()
    for col in ("x", "y", "view_x", "view_y", "t"):
        valid[col] = pd.to_numeric(valid[col], errors="coerce")
    valid = valid.dropna(subset=[*keys, "x", "y", "view_x", "view_y", "t"])
    valid = valid[valid.t.between(*LINEUP_T)]
    norm = np.hypot(valid.view_x, valid.view_y)
    valid = valid[norm > 0].copy()
    if valid.empty:
        return []
    if "plant" in contextual_rounds:
        plant_keys = [*keys, "player_id"]
        valid = valid.merge(contextual_rounds[plant_keys + ["plant"]].drop_duplicates(plant_keys),
                            on=plant_keys, how="left")
    valid["angle_rad"] = np.arctan2(valid.view_y, valid.view_x)

    if {"game_id", "player_id", "team_id", "agent"}.issubset(contextual_rounds.columns):
        contextual_rounds = contextual_rounds.merge(_context(contextual_rounds), on=["game_id", "player_id"],
                                                     how="left")
    agent_rounds = (contextual_rounds.drop_duplicates([*keys, "agent"]).groupby("agent")
                    .size().to_dict())
    names = player_names()
    direction_eps = 2 * np.sin(np.radians(LINEUP_ANGLE / 2))
    out = []
    for (agent, ability), group in valid.groupby(["agent", "ability"]):
        positions = group[["x", "y"]].to_numpy(dtype=float)
        position_labels = DBSCAN(eps=SPOT_RADIUS, min_samples=1).fit_predict(positions)
        for position_label in set(position_labels):
            at_position = group.iloc[np.flatnonzero(position_labels == position_label)]
            directions = np.column_stack((np.cos(at_position.angle_rad), np.sin(at_position.angle_rad)))
            direction_labels = DBSCAN(eps=direction_eps, min_samples=1).fit_predict(directions)
            for direction_label in set(direction_labels):
                c = at_position.iloc[np.flatnonzero(direction_labels == direction_label)]
                round_keys = [*keys, *( ["team_id"] if "team_id" in c else [])]
                r = c.drop_duplicates(round_keys)
                if len(r) < min_rounds:
                    continue
                x, y = float(c.x.median()), float(c.y.median())
                sin_mean = float(np.sin(c.angle_rad).mean())
                cos_mean = float(np.cos(c.angle_rad).mean())
                angle = float(np.degrees(np.arctan2(sin_mean, cos_mean)) % 360)
                top_players = c.player_id.value_counts().index[:2]
                agent_context = contextual_rounds[contextual_rounds.agent == agent]
                by_patch, by_buy, by_context, outcome = _round_metrics(agent_context, r)
                out.append(Lineup(
                    agent=agent, ability=ability, x=x, y=y, angle=angle, rounds=len(r),
                    of_rounds=int(agent_rounds.get(agent, len(r))), t_med=float(c.t.median()),
                    callout=maps.callout(map_name, x, y), toward=aim_toward(map_name, x, y, angle),
                    players=[n for n in (names.get(p, p) for p in top_players) if isinstance(n, str) and n],
                    series=r.series_id.nunique(), vod=_vod(r), points=c[["x", "y"]].to_numpy(),
                    by_patch=by_patch, by_buy=by_buy, by_context=by_context, outcome=outcome,
                    plants=plant_counts(contextual_rounds, r),
                ))
    return sorted(out, key=lambda ln: (-ln.share, -ln.rounds, ln.agent, ln.ability, ln.x, ln.y, ln.angle))


def shown_lineups(lineups_: list[Lineup]) -> list[Lineup]:
    """Keep the most repeated lineups, only when they account for at least a quarter of agent-rounds."""
    return sorted((ln for ln in lineups_ if ln.share >= LINEUP_MIN_SHARE),
                  key=lambda ln: (-ln.share, -ln.rounds, ln.agent, ln.ability, ln.x, ln.y, ln.angle))[:LINEUP_MAX]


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
    vod: list[dict] = field(default_factory=list)  # latest games with it: date, map number, opponent, round numbers
    by_comp: dict[str, list[int]] = field(default_factory=dict)   # team composition -> [rounds with it, rounds with the agent]
    by_patch: dict[str, list[int]] = field(default_factory=dict)  # game patch -> [rounds with it, rounds with the agent]
    aim: float | None = None  # circular mean aim in degrees, or None when directions are too dispersed
    aim_spread: float | None = None  # circular standard deviation of aim, in degrees
    toward: str = ""  # first callout entered by a sufficiently consistent aim ray
    by_buy: dict[str, list[int]] = field(default_factory=dict)  # buy type -> [rounds with it, rounds with the agent]
    by_context: dict[str, list[int]] = field(default_factory=dict)  # patch|buy -> [rounds with it, rounds with the agent]
    outcome: dict[str, list[int]] = field(default_factory=dict)  # patch|buy -> with/without wins and round counts
    line_aim: float | None = None  # circular mean direction for line-like utility such as Toxic Screen
    plants: dict[str, int] = field(default_factory=dict)  # plant zone -> distinct rounds with the set-up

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


def league_rate_counts(spot: Spot, casts: pd.DataFrame, rounds: pd.DataFrame) -> tuple[int, int]:
    """League agent-rounds with the ability near this spot, and the denominator for that share."""
    keys = ["series_id", "game_id", "round"]
    if "team_id" in rounds and "team_id" in casts:
        keys.append("team_id")
    if rounds.empty or not set(keys + ["agent"]).issubset(rounds.columns):
        return 0, 0
    agent_rounds = rounds.loc[rounds.agent == spot.agent, keys].drop_duplicates()
    if agent_rounds.empty:
        return 0, 0
    if casts.empty or not set(keys + ["agent", "ability", "x", "y"]).issubset(casts.columns):
        return 0, len(agent_rounds)
    at_ability = casts.loc[(casts.agent == spot.agent) & (casts.ability == spot.ability)].copy()
    if at_ability.empty:
        return 0, len(agent_rounds)
    x = pd.to_numeric(at_ability.x, errors="coerce")
    y = pd.to_numeric(at_ability.y, errors="coerce")
    if spot.ability in WALL_LINES and spot.line_aim is not None and {"view_x", "view_y"}.issubset(at_ability.columns):
        vx = pd.to_numeric(at_ability.view_x, errors="coerce")
        vy = pd.to_numeric(at_ability.view_y, errors="coerce")
        aim = np.degrees(np.arctan2(vy, vx)) % 360
        distance = np.hypot(x - spot.x, y - spot.y)
        same_direction = np.abs((aim - spot.line_aim + 180) % 360 - 180) <= WALL_SAME_DEG
        near = at_ability.loc[(distance <= WALL_SAME_M * 100) & same_direction, keys].drop_duplicates()
    else:
        near = at_ability.loc[np.hypot(x - spot.x, y - spot.y) <= 2 * SPOT_RADIUS, keys].drop_duplicates()
    used = near.merge(agent_rounds, on=keys).drop_duplicates(keys)
    return len(used), len(agent_rounds)


def league_rate(spot: Spot, casts: pd.DataFrame, rounds: pd.DataFrame) -> float:
    """Share of league agent-rounds with this ability cast at the spot or along the same wall."""
    count, total = league_rate_counts(spot, casts, rounds)
    return count / total if total else 0.0


def rounds_won(rounds: pd.DataFrame, map_name: str) -> tuple[int, int]:
    """Return distinct team-rounds won and played for an already scoped set of player-rounds."""
    if rounds.empty:
        return 0, 0
    data = round_context(rounds, map_name)
    keys = [column for column in ("series_id", "game_id", "round") if column in data]
    if not keys:
        return 0, len(data)
    for column in ("team_id", "side"):
        if column in data:
            keys.append(column)
    data = data.drop_duplicates(keys)
    if "won" not in data:
        return 0, len(data)
    return int(data.won.fillna(False).sum()), len(data)


def op_team_shares(league_pr: pd.DataFrame) -> list[float]:
    """Main Operator-holder share for every eligible league team on this map and side."""
    identity = {"series_id", "game_id", "round", "team_id", "player_id", "primary"}
    if league_pr.empty or not identity.issubset(league_pr.columns):
        return []
    data = league_pr.drop_duplicates(["series_id", "game_id", "round", "team_id", "player_id"])
    shares = []
    for _, team in data.groupby("team_id"):
        rounds = team[["series_id", "game_id", "round"]].drop_duplicates()
        total = len(rounds)
        if total < OP_TEAM_MIN_ROUNDS:
            continue
        holders = [len(holder[["series_id", "game_id", "round"]].drop_duplicates())
                   for _, holder in team[team.primary == "operator"].groupby("player_id")]
        shares.append(max(holders, default=0) / total)
    return shares


def spots(casts: pd.DataFrame, rounds: pd.DataFrame, min_rounds: int = MIN_SPOT_ROUNDS) -> list[Spot]:
    """Cluster casts into spots per (agent, ability).

    casts:  defense casts in scope (one map, as returned by scope())
    rounds: the defense player-rounds in scope (series_id, game_id, round, player_id, agent), the denominator
    """
    from sklearn.cluster import DBSCAN

    names = player_names()
    map_name = casts.attrs["map"]
    out = []
    rounds = round_context(rounds, map_name)
    ctx = _context(rounds)
    casts = casts.merge(ctx, on=["game_id", "player_id"], how="left")
    round_columns = [c for c in ("buy", "won", "plant") if c in rounds]
    if round_columns:
        casts = casts.merge(rounds[["series_id", "game_id", "round", "player_id", *round_columns]]
                            .drop_duplicates(["series_id", "game_id", "round", "player_id"]),
                            on=["series_id", "game_id", "round", "player_id"], how="left")
    round_keys = ["series_id", "game_id", "round", "agent"]
    if "team_id" in rounds:
        round_keys.append("team_id")
    ar = rounds.drop_duplicates(round_keys).merge(
        ctx, on=["game_id", "player_id"], how="left")
    comp_den = ar.groupby(["agent", "comp"]).size().to_dict()    # rounds with the agent, per composition
    for (agent, ability), g in casts.groupby(["agent", "ability"]):
        if len(g) < min_rounds:
            continue
        labels = DBSCAN(eps=SPOT_RADIUS, min_samples=min_rounds).fit_predict(g[["x", "y"]].to_numpy())
        for lab in set(labels) - {-1}:
            c = g[labels == lab]
            rkeys = ["series_id", "game_id", "round"] + (["team_id"] if "team_id" in c else [])
            r = c.drop_duplicates(rkeys)
            if len(r) < min_rounds:
                continue
            x, y = float(c.x.median()), float(c.y.median())
            bands = {name: float(((c.t >= lo) & (c.t < hi)).mean()) for lo, hi, name in TIME_BANDS}
            top_players = c.player_id.value_counts().index[:2]
            agent_ar = ar[ar.agent == agent]
            by_patch, by_buy, by_context, outcome = _round_metrics(agent_ar, r)
            aim, aim_spread, toward, line_aim = None, None, "", None
            if ability in WALL_LINES and {"view_x", "view_y"}.issubset(c.columns):
                view_x = pd.to_numeric(c.view_x, errors="coerce").to_numpy(dtype=float)
                view_y = pd.to_numeric(c.view_y, errors="coerce").to_numpy(dtype=float)
                valid_view = np.isfinite(view_x) & np.isfinite(view_y) & (np.hypot(view_x, view_y) > 0)
                line_aim, _ = circular_stats(np.arctan2(view_y[valid_view], view_x[valid_view]))
            if ability in THROWN_PLACED and {"view_x", "view_y"}.issubset(c.columns):
                view_x = pd.to_numeric(c.view_x, errors="coerce").to_numpy(dtype=float)
                view_y = pd.to_numeric(c.view_y, errors="coerce").to_numpy(dtype=float)
                valid_view = np.isfinite(view_x) & np.isfinite(view_y) & (np.hypot(view_x, view_y) > 0)
                direction, aim_spread = circular_stats(np.arctan2(view_y[valid_view], view_x[valid_view]))
                if direction is not None and aim_spread is not None and aim_spread <= THROWN_MAX_SPREAD:
                    aim = direction
                    toward = aim_toward(map_name, x, y, aim)
            out.append(Spot(
                agent=agent, ability=ability, x=x, y=y, rounds=len(r), of_rounds=len(agent_ar),
                callout=maps.callout(map_name, x, y), near=maps.callout(map_name, x, y, toward=True),
                players=[names.get(p, p) for p in top_players], bands=bands,
                series=r.series_id.nunique(), points=c[["x", "y"]].to_numpy(), vod=_vod(r),
                by_comp={k: [int(v), int(comp_den.get((agent, k), v))] for k, v in r.groupby("comp").size().items() if k},
                aim=aim, aim_spread=aim_spread, toward=toward, by_patch=by_patch, by_buy=by_buy,
                by_context=by_context, outcome=outcome, line_aim=line_aim, plants=plant_counts(rounds, r),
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
OP_LEAD_KILLS = 4        # kills before an angle is named in the Operator headline
OP_PCT_KILLS = 10        # kills before timing bands are shown as percentages rather than counts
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
    bands: dict[str, float] = field(default_factory=dict)  # share of the kills in each time band (OP_BANDS)


@dataclass
class OpProfile:
    holders: list[dict]          # per player: name, agents, rounds with Operator, rounds, kills
    spots: list[OpSpot]
    league_share: float          # share of player-rounds with an Operator in the league, same map and side
    rounds: int                  # rounds in scope
    angles: list[OpAngle] = field(default_factory=list)
    league_opening: float = float("nan")  # share of Operator kills, league, same map and side, that open the round
    league_op_rounds: int = 0  # player-rounds with an Operator in the league reference
    league_rounds: int = 0  # player-rounds in the league reference
    team_shares: list[float] = field(default_factory=list)  # main-holder share for eligible other teams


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
                        "t_med": float(mine.t.median()) if len(mine) and "t" in mine else float("nan"),
                        "bands": op_bands(mine.t) if len(mine) and "t" in mine else {}})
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
                     angles=operator_angles(kills, map_name, names), league_opening=_league_opening(map_name, side),
                     league_op_rounds=int((league["primary"] == "operator").sum()) if len(league) else 0,
                     league_rounds=len(league), team_shares=op_team_shares(league))


def op_bands(t: pd.Series) -> dict[str, float]:
    """Share of kills in each time band after the buy phase: 0-20 s, 20-40 s, 40 s+."""
    t = pd.Series(t).dropna()
    return {name: float(((t >= lo) & (t < hi)).mean()) for lo, hi, name in OP_BANDS} if len(t) else {}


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
            x=x, y=y, vx=vx, vy=vy, bands=op_bands(g.t),
        ))
    out.sort(key=lambda a: (-a.kills, -a.opening))
    return out[:top]
