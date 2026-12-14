"""Backtest of the roster report: would it have told a coach where a reshuffled team sets up?

For every team that took in 2 or more new players in 2026 (held out from all tuning), and every
map where that team then played at least MIN_ROUNDS defense rounds:
  report   built from the five players' own history before the team's first match together
  league   built the same way from every team in the league before that date (what you get
           without scouting the players), for the same agents
  actual   the team's own spots after that date

recall     share of the team's main spots (shown in the report: top PER_AGENT per agent) that a report had
precision  share of a report's spots, for the agents the team played, that the team then used

Writes aggregates to eval/report_backtest.md.  Usage:  python -m carryover.backtest
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import pandas as pd

from . import config, habits, utility
from .moves import moves
from .scout import _same, shown

MIN_ROUNDS = 20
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


def run() -> pd.DataFrame:
    rows = []
    for c in cohorts():
        pr = habits.player_rounds()
        mine = pr[(pr.team_id == c["team_id"]) & (pr.side == "defender")]
        for map_name in mine["map"].unique():
            a_casts, a_pr = utility.scope(map_name, team_id=c["team_id"], after=c["start"])
            n = len(a_pr[["series_id", "game_id", "round"]].drop_duplicates())
            if n < MIN_ROUNDS or a_casts.empty:
                continue
            actual = utility.spots(a_casts, a_pr, min_rounds=2)
            agents = {s.agent for s in actual}
            if not agents:
                continue
            p_casts, p_pr = utility.scope(map_name, players=c["players"], before=c["start"])
            l_casts, l_pr = utility.scope(map_name, before=c["start"])
            l_pr = l_pr[l_pr.agent.isin(agents)]
            l_casts = l_casts[l_casts.agent.isin(agents)]
            P = shown(_restrict(utility.spots(p_casts, p_pr), agents)) if len(p_casts) else []
            L = shown(utility.spots(l_casts, l_pr)) if len(l_casts) else []
            A = shown(actual)
            hit = lambda x, pool: any(_same(x, y) for y in pool)  # noqa: E731
            p_only = [x for x in P if not hit(x, L)]          # what scouting the players adds
            a_not_l = [x for x in A if not hit(x, L)]         # team spots the league report misses
            covered = {x.agent for x in P}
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
            })
    df = pd.DataFrame(rows)
    df.to_parquet(config.CACHE_DIR / habits.DERIVED / "report_backtest.parquet", index=False)
    return df


def write(df: pd.DataFrame) -> str:
    from .evaluate import wilson

    def rate(k: int, n: int) -> str:
        if n == 0:
            return "-"
        lo, hi = wilson(int(k), int(n))
        return f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})"

    s = df.sum(numeric_only=True)
    lines = [
        "# Backtest of the roster report",
        "",
        f"Generated by `python -m carryover.backtest` on {datetime.now():%Y-%m-%d}. Aggregates only.",
        "",
        f"Cases: {len(df)} team-maps from {df.team_id.nunique()} teams that took in 2 or more new players in 2026 "
        f"(held out from all tuning), each with at least {MIN_ROUNDS} defense rounds on that map afterwards. "
        f"In {(df.history_rounds == 0).sum()} of them the players had no defense rounds on that map before the change.",
        "",
        "Main spots: the team's defensive set-up spots after the change (top 4 per agent, used in at least 15% of rounds). "
        "A spot counts as predicted when a report showed the same ability within 6 m. "
        "League report: the same method on every team in the league before the change, for the agents the team played. "
        "Player report: the five players' own history, any team. Pooled over cases, Wilson 95% intervals.",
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
        f"| Spots only the player report had (not in the league report) that the team then used | {rate(s.added_used, s.added_n)} |",
        f"| Main spots the league report missed that the player report had | {rate(s.missed_found, s.missed_by_league)} |",
        "",
    ]
    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write(run()))
