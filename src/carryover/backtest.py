"""Backtest of the roster report: would it have told a coach where a reshuffled team sets up?

For every team that took in 2 or more new players in 2026 (held out from all tuning), and every
map where that team then played at least MIN_ROUNDS rounds on the side tested (defense, then attack):
  report   built from the five players' own history before the team's first match together
  league   built the same way from every team in the league before that date (what you get
           without scouting the players), for the same agents
  actual   the team's own spots in matches after its first match on each map

recall     share of the team's later main spots (shown in the report: top PER_AGENT per agent) that a report had
precision  share of a report's spots, for the agents from the first match on that map, that the team later used
control    for each "their own" spot, how often the league's other teams then used that same spot under the same
           rule: what the figure would be if the spot had nothing to do with these players

Writes aggregates to eval/report_backtest.md.  Usage:  python -m carryover.backtest
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import numpy as np

from . import config, habits, utility
from .moves import moves
from .scout import _is_own, _league_layer, _same_setup, shown

MIN_ROUNDS = 20
ROUND = ["series_id", "game_id", "round"]
OUT = config.REPO_ROOT / "eval" / "report_backtest.md"


def cohorts() -> list[dict]:
    """Teams that took in 2+ new players in the same month of 2026."""
    groups = defaultdict(list)
    for m in moves():
        if m.after.first[:4] == "2026":
            groups[(m.after.team_id, m.after.first[:7])].append(m)
    out = []
    rosters = pd.read_csv(config.META_DIR / "rosters.csv", dtype=str)
    rosters = rosters[rosters.title == "val"]
    dates = utility.series_dates()
    for (team_id, _), ms in groups.items():
        if len(ms) < 2:
            continue
        start = min(m.after.first for m in ms)[:10]
        later = sorted({s for s in rosters[rosters.team_id == team_id].series_id if dates.get(s, "") >= start},
                       key=lambda s: dates[s])
        if not later:
            continue
        players = sorted(rosters[(rosters.series_id == later[0]) & (rosters.team_id == team_id)].player_id.unique())
        out.append({"team_id": team_id, "start": start, "players": players, "new": len(ms)})
    return out


def _restrict(spots, agents):
    return [s for s in spots if s.agent in agents]


def first_series(rounds: pd.DataFrame) -> tuple[str | None, list[str]]:
    """Return the earliest series and its agents, matching the coach page's first-match restriction."""
    if rounds.empty:
        return None, []
    first = rounds.sort_values(["date", "series_id"]).series_id.iloc[0]
    agents = sorted(rounds.loc[rounds.series_id == first, "agent"].unique())
    return first, agents


def _after_first(casts: pd.DataFrame, rounds: pd.DataFrame, first: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove the first match from evaluation inputs while preserving cast context metadata."""
    later_casts = casts.loc[casts.series_id != first].copy()
    later_casts.attrs.update(casts.attrs)
    later_rounds = rounds.loc[rounds.series_id != first].copy()
    return later_casts, later_rounds


def _same_lineup(a: utility.Lineup, b: utility.Lineup) -> bool:
    return (a.ability == b.ability
            and np.hypot(a.x - b.x, a.y - b.y) <= utility.SPOT_RADIUS
            and utility.angle_diff(a.angle, b.angle) <= utility.LINEUP_ANGLE)


def bt_path(side: str):
    name = "report_backtest" if side == "defender" else "report_backtest_attack"
    return config.CACHE_DIR / habits.DERIVED / f"{name}.parquet"


def calls_path(side: str):
    """One row per 'their own' spot: whether the team used it, and the share of other teams that did."""
    return bt_path(side).with_name(bt_path(side).stem + "_calls.parquet")


def used_by(x, casts: pd.DataFrame) -> bool:
    """Did these casts include the spot x? The rule of the backtest: one agent's casts of the same ability, grouped
    like the report's spots, in at least 2 rounds, with their centre on the same set-up as x."""
    from sklearn.cluster import DBSCAN

    for _, g in casts[casts.ability == x.ability].groupby("agent"):
        if len(g) < 2:
            continue
        labels = DBSCAN(eps=utility.SPOT_RADIUS, min_samples=2).fit_predict(g[["x", "y"]].to_numpy())
        for label in set(labels) - {-1}:
            c = g[labels == label]
            if len(c.drop_duplicates(ROUND)) < 2:
                continue
            aim = None
            if x.ability in utility.WALL_LINES:
                vx, vy = (pd.to_numeric(c[k], errors="coerce").to_numpy(float) for k in ("view_x", "view_y"))
                seen = np.isfinite(vx) & np.isfinite(vy) & (np.hypot(vx, vy) > 0)
                aim, _ = utility.circular_stats(np.arctan2(vy[seen], vx[seen]))
            if _same_setup(x, SimpleNamespace(ability=x.ability, x=float(c.x.median()), y=float(c.y.median()),
                                              line_aim=aim)):
                return True
    return False


def other_teams(map_name: str, cohort: dict, side: str, n: int) -> list[tuple[set, pd.DataFrame, pd.DataFrame | None]]:
    """The control group on one map: every other team in the same period with none of the five players and at least
    MIN_ROUNDS rounds after its own first match. For each: the agents of that first match, its later casts, and those
    casts cut to the subject's number of rounds n (None when it played fewer)."""
    casts, rounds = utility.scope(map_name, after=cohort["start"], side=side, exclude_team=cohort["team_id"])
    out = []
    for _, mine in rounds.groupby("team_id"):
        if mine.player_id.isin(cohort["players"]).any():
            continue
        first, agents = first_series(mine)
        mine = mine[mine.series_id != first]
        order = mine[ROUND + ["date"]].drop_duplicates().sort_values(["date", *ROUND])
        if len(order) < MIN_ROUNDS:
            continue
        own = casts[casts.player_id.isin(mine.player_id.unique())].merge(mine[ROUND + ["player_id"]],
                                                                       on=ROUND + ["player_id"])
        out.append((set(agents), own, own.merge(order.head(n)[ROUND], on=ROUND) if len(order) >= n else None))
    return out


def control_rows(spots: list, kind: str, used: list[bool], others: list, base: dict) -> list[dict]:
    """For each spot: did the team use it, and what share of the other teams did. With the agents of the first match
    known, only teams that also played that agent in theirs are compared."""
    rows = []
    for x, hit in zip(spots, used):
        peers = [o for o in others if kind == "before" or x.agent in o[0]]
        every = [used_by(x, casts) for _, casts, _ in peers]
        equal = [used_by(x, cut) for _, _, cut in peers if cut is not None]
        rows.append({**base, "kind": kind, "agent": x.agent, "ability": x.ability, "hit": bool(hit),
                     "others": len(every), "others_share": float(np.mean(every)) if every else np.nan,
                     "equal": len(equal), "equal_share": float(np.mean(equal)) if equal else np.nan})
    return rows


def compare_with_others(calls: pd.DataFrame, kind: str, share: str = "others_share", reps: int = 4000) -> dict | None:
    """Their use of the spots against the other teams' use of the same spots, with a 95% interval that resamples
    teams."""
    rows = calls[(calls.kind == kind) & calls[share].notna()] if len(calls) else calls
    if not len(rows):
        return None
    gap = rows.hit.astype(float) - rows[share]
    codes, teams = pd.factorize(rows.team_id)
    total, count = np.bincount(codes, weights=gap), np.bincount(codes)
    drawn = np.random.default_rng(0).integers(0, len(teams), size=(reps, len(teams)))
    boots = total[drawn].sum(axis=1) / count[drawn].sum(axis=1)
    return {"spots": len(rows), "team": float(rows.hit.mean()), "others": float(rows[share].mean()),
            "gap": float(gap.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


def run(side: str = "defender") -> pd.DataFrame:
    rows, calls = [], []
    for c in cohorts():
        pr = habits.player_rounds()
        mine = pr[(pr.team_id == c["team_id"]) & (pr.side == side)]
        for map_name in mine["map"].unique():
            a_casts, a_pr = utility.scope(map_name, team_id=c["team_id"], after=c["start"], side=side)
            first, first_agents = first_series(a_pr)
            if first is None:
                continue
            a_casts, a_pr = _after_first(a_casts, a_pr, first)
            n = len(a_pr[["series_id", "game_id", "round"]].drop_duplicates())
            if n < MIN_ROUNDS or a_casts.empty:
                continue
            actual = utility.spots(a_casts, a_pr, min_rounds=2)
            agents = set(first_agents)
            if not agents or not actual:
                continue
            p_casts, p_pr = utility.scope(map_name, players=c["players"], before=c["start"], side=side)
            # (b) per-agent analysis: use the agents from the roster's first match on this map;
            # evaluate both reports against its later matches only.
            P_all = shown(utility.spots(p_casts, p_pr)) if len(p_casts) else []
            P = _restrict(P_all, agents)
            p_thrown = utility.thrown_scope(map_name, p_pr, side) if len(p_pr) else pd.DataFrame()
            P_lineups = utility.shown_lineups(utility.lineups(p_thrown, p_pr)) if len(p_thrown) else []
            P_lineups = _restrict(P_lineups, agents)
            a_thrown = utility.thrown_scope(map_name, a_pr, side) if len(a_pr) else pd.DataFrame()
            actual_lineups = utility.lineups(a_thrown, a_pr, min_rounds=2) if len(a_thrown) else []
            L, L_casts, L_pr = _league_layer(
                map_name, agents, c["start"], exclude_players=c["players"], side=side)
            A = shown(actual)
            hit = lambda x, pool: any(_same_setup(x, y) for y in pool)  # noqa: E731
            # (a) the report exactly as a coach would see it before the first match, evaluated on those same
            # later matches: the players' set-ups on every agent they played, plus the league standards.
            LX, LX_casts, LX_pr = (_league_layer(
                map_name, {x.agent for x in P_all}, c["start"], exclude_players=c["players"], side=side)
                if P_all else ([], pd.DataFrame(), pd.DataFrame()))
            X = P_all + [x for x in LX if not hit(x, P_all)]
            x_own = [x for x in P_all if _is_own(x, LX, utility.league_rate(x, LX_casts, LX_pr))]
            p_only = [x for x in P if _is_own(x, L, utility.league_rate(x, L_casts, L_pr))]
            a_not_l = [x for x in A if not hit(x, L)]         # team spots the league report misses
            covered = {x.agent for x in P}
            if x_own or p_only:
                others = other_teams(map_name, c, side, n)
                base = {"team_id": c["team_id"], "map": map_name}
                calls += control_rows(p_only, "agents", [hit(x, actual) for x in p_only], others, base)
                calls += control_rows(x_own, "before", [hit(x, actual) for x in x_own], others, base)
            rows.append({
                "team_id": c["team_id"], "start": c["start"], "map": map_name,
                "rounds_after": n, "history_rounds": len(p_pr[["series_id", "game_id", "round"]].drop_duplicates()),
                "main": len(A),
                "recall_league": sum(hit(x, L) for x in A),
                "recall_players": sum(hit(x, P) for x in A),
                "recall_both": sum(hit(x, L) or hit(x, P) for x in A),
                "main_covered": sum(x.agent in covered for x in A),
                "recall_players_covered": sum(hit(x, P) for x in A if x.agent in covered),
                "recall_league_covered": sum(hit(x, L) for x in A if x.agent in covered),
                "league_n": len(L), "league_used": sum(hit(x, actual) for x in L),
                "players_n": len(P), "players_used": sum(hit(x, actual) for x in P),
                "added_n": len(p_only), "added_used": sum(hit(x, actual) for x in p_only),
                "missed_by_league": len(a_not_l), "missed_found": sum(hit(x, P) for x in a_not_l),
                "x_recall": sum(hit(x, X) for x in A), "x_n": len(X), "x_used": sum(hit(x, actual) for x in X),
                "x_own_n": len(x_own), "x_own_used": sum(hit(x, actual) for x in x_own),
                "lineup_n": len(P_lineups),
                "lineup_used": sum(any(_same_lineup(x, y) for y in actual_lineups) for x in P_lineups),
            })
    df = pd.DataFrame(rows)
    df.to_parquet(bt_path(side), index=False)
    pd.DataFrame(calls).to_parquet(calls_path(side), index=False)
    return df


def _control_section(calls: pd.DataFrame, side: str) -> list[str]:
    lines = ["### Control: the same spots, other teams", "",
             "Would any team have used these spots? For each 'their own' spot, the same rule is applied to every other "
             "team on the same map and period (none of the five players, at least "
             f"{MIN_ROUNDS} {utility.SIDES[side]} rounds after its own first match). With the agents of the first match "
             "known, only teams that also played that agent are compared. Equal rounds: each other team is cut to the "
             "number of rounds the roster played. Spots with no comparable team are left out, so the first column can "
             "differ from the table above. 95% intervals resample teams.", "",
             "| 'Their own' spots | Spots compared | Used by the roster | Used by the other teams | Gap in points |",
             "|---|---|---|---|---|"]
    for kind, label in (("agents", "Agents of the first match"), ("before", "Before the first match, every agent")):
        for share, extra in (("others_share", ""), ("equal_share", ", equal rounds")):
            c = compare_with_others(calls, kind, share)
            if c:
                lines.append(f"| {label}{extra} | {c['spots']} | {c['team']:.0%} | {c['others']:.0%} | "
                             f"{c['gap'] * 100:+.0f} ({c['lo'] * 100:+.0f} to {c['hi'] * 100:+.0f}) |")
    return lines + [""]


def _section(df: pd.DataFrame, side: str, calls: pd.DataFrame | None = None) -> list[str]:
    from .evaluate import wilson

    def rate(k: int, n: int) -> str:
        if n == 0:
            return "-"
        lo, hi = wilson(int(k), int(n))
        return f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})"

    s = df.sum(numeric_only=True)
    word = utility.SIDES[side]
    lines = [
        f"## {word.title()}",
        "",
        f"Cases: {len(df)} team-maps from {df.team_id.nunique()} teams that took in 2 or more new players in 2026 "
        f"(held out from all tuning), each with at least {MIN_ROUNDS} {word} rounds on that map after its first match. "
        f"In {(df.history_rounds == 0).sum()} of them the players had no {word} rounds on that map before the change.",
        "",
        f"Main spots: the team's {word} set-up spots after its first match on that map (top 4 per agent, ties kept, used in at least 15% of rounds). "
        "A spot counts as predicted when a report showed the same ability within 6 m "
        f"(Toxic Screen: within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees of aim). A shown spot counts as used when "
        f"the team then set the same thing, by that rule, in at least 2 {word} rounds. A team is followed to the end of the data, later line-up changes included. League standards are built from "
        "every other player in the league before the change (the five players excluded), as in the report. "
        "Pooled over cases, Wilson 95% intervals.",
        "",
        "### The report as a coach sees it before the first match",
        "",
        "The five players' set-ups on every agent they played before, plus the league standards for those agents. "
        "Nothing here uses what the team did afterwards.",
        "",
        "| Question | Answer |",
        "|---|---|",
        f"| Main spots the report showed | {rate(s.x_recall, s.main)} |",
        f"| Report spots the team then used | {rate(s.x_used, s.x_n)} |",
        f"| 'Their own' spots (no shown standard within 6 m; Toxic Screen within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees of aim; league rate below {utility.OWN_MAX_LEAGUE:.0%}) the team then used | {rate(s.x_own_used, s.x_own_n)} |",
        "",
        "### Per agent: agents from the first match, evaluated on later matches",
        "",
        "Both reports are restricted to the agents the roster played in its first match on that map; they are "
        "evaluated on its later matches. Player report: the five players' own history, any team.",
        "",
        "| Question | Answer |",
        "|---|---|",
        f"| Main spots the league report already showed | {rate(s.recall_league, s.main)} |",
        f"| Main spots the player report showed | {rate(s.recall_players, s.main)} |",
        f"| Main spots shown by either report | {rate(s.recall_both, s.main)} |",
        f"| ...only for agents the players had history on: player report | {rate(s.recall_players_covered, s.main_covered)} |",
        f"| ...only for agents the players had history on: league report | {rate(s.recall_league_covered, s.main_covered)} |",
        f"| League report spots the team then used | {rate(s.league_used, s.league_n)} |",
        f"| Player report spots the team then used | {rate(s.players_used, s.players_n)} |",
        f"| Player-history 'their own' spots (no shown standard within 6 m; Toxic Screen within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees of aim; league rate below {utility.OWN_MAX_LEAGUE:.0%}) that the team then used | {rate(s.added_used, s.added_n)} |",
        f"| Main spots the league report missed that the player report had | {rate(s.missed_found, s.missed_by_league)} |",
        "",
        *(_control_section(calls, side) if calls is not None and len(calls) else []),
        "### Lineups: the throws they repeat",
        "",
        "The players' history, restricted to the agents from the roster's first match on that map. A lineup is used "
        "when the team repeats the same ability within 3 m and 20 degrees in at least 2 later rounds; the report "
        "lists lineups used in at least 3 history rounds and at least 25% of the rounds with that agent.",
        "",
        "| Question | Answer |",
        "|---|---|",
        f"| Lineups shown from the players' history that the team later used | {rate(s.lineup_used, s.lineup_n)} |",
        "",
    ]
    return lines


def write(dfs: dict[str, pd.DataFrame]) -> str:
    lines = ["# Backtest of the roster report", "",
             f"Generated by `python -m carryover.backtest` on {datetime.now():%Y-%m-%d}. Aggregates only. "
             "Defense first; attack uses the same method on attack rounds.", ""]
    for side, df in dfs.items():
        lines += _section(df, side, pd.read_parquet(calls_path(side)) if calls_path(side).exists() else None)
    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    import sys

    sides = [a for a in sys.argv[1:] if a in utility.SIDES] or list(utility.SIDES)
    for name in sides:
        run(name)
    if all(bt_path(name).exists() for name in utility.SIDES):
        print(write({name: pd.read_parquet(bt_path(name)) for name in utility.SIDES}))
