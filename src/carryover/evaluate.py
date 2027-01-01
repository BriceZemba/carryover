"""Evaluation harness: how much of each habit survives a team change?

For every move (two stints on different teams, at least 3 series each), the rounds seen
on the old team are used to predict the rounds on the new team. Two references:

  league prior  what a coach knows without scouting the player: the league distribution
                for the player's role (and map, for zones), the player's own rounds excluded
  stayers       players who did not move; each stint is split at its longest internal break
                (an event or season boundary), so the prediction spans time without a move

Score: information gain, in bits per round, of the player-specific prediction over the
league prior. The player prediction is the old-side distribution smoothed toward the prior
with ALPHA pseudo-rounds (ALPHA is chosen on the 2025 tuning set). Positive gain = scouting
the player helps; zero = no better than the league.

Carryover share = movers' mean gain / stayers' mean gain
  1 = the habit is as useful after a move as if the player had stayed
  0 = after a move, scouting the old team is no better than knowing the league

Moves that start in 2025 are the tuning set; moves that start in 2026 are held out.
Only aggregates are written to eval/results.md; per-player rows stay in the git-ignored cache.

Usage:  python -m carryover.evaluate
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from . import config, habits
from .moves import MIN_SERIES, ROLES, moves, stints

ALPHAS = (5, 10, 20, 50, 100, 200, 500, 1000, 2000)   # candidate smoothing strengths, tuned on 2025
RESULTS = config.REPO_ROOT / "eval" / "results.md"
HABITS = {
    "H1 main role": ("rounds", "role", ()),
    "H2 agent": ("rounds", "agent", ("role",)),
    "H5 Operator at end of buy phase": ("rounds", "operator", ("role",)),
    "H3 defensive zone": ("contacts", "zone", ("map", "role")),
    "H4 defense setup utility zone": ("setups", "zone", ("map", "role")),
}


@dataclass
class Pair:
    kind: str              # "move" or "stay"
    player_id: str
    a: list[str]           # series before
    b: list[str]           # series after
    gap_days: int
    year: str              # year the "after" side starts
    group: bool


def _days(a: str, b: str) -> int:
    f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
    return (f(b) - f(a)).days


def series_start() -> dict[str, str]:
    meta = pd.read_csv(config.META_DIR / "games.csv", dtype=str)
    meta = meta[meta.title == "val"]
    return meta.groupby("series_id").started_at.min().to_dict()


def pairs() -> list[Pair]:
    out = [
        Pair("move", m.player_id, m.before.series, m.after.series, m.gap_days, m.after.first[:4], m.group)
        for m in moves()
    ]
    starts = series_start()
    for pid, runs in stints().items():
        for s in runs:
            if len(s.series) < 2 * MIN_SERIES:
                continue
            gaps = [_days(starts[x], starts[y]) for x, y in zip(s.series, s.series[1:])]
            # Split at the longest break that leaves MIN_SERIES series on each side.
            gap, i = max((gaps[i], i) for i in range(MIN_SERIES - 1, len(gaps) - MIN_SERIES + 1))
            a, b = s.series[: i + 1], s.series[i + 1 :]
            out.append(Pair("stay", pid, a, b, gap, starts[b[0]][:4], False))
    return out


class Tables:
    """Per-round tables loaded once, with league counts for the priors."""

    def __init__(self) -> None:
        pr = habits.player_rounds()
        pr = pr[pr.agent != ""].copy()  # 46 series have rounds with no agent recorded
        pr["role"] = pr.agent.map(lambda a: ROLES.get(a, "unknown"))
        pr["operator"] = np.where(pr["primary"] == "operator", "Operator", "no Operator")
        fc = habits.first_contacts()
        fc = fc[(fc.side == "defender") & (fc.agent != "")].dropna(subset=["x", "y"]).copy()
        fc["role"] = fc.agent.map(lambda a: ROLES.get(a, "unknown"))
        fc["zone"] = -1
        for m, idx in fc.groupby("map").groups.items():
            sub = fc.loc[idx]
            fc.loc[idx, "zone"] = habits.assign_zone(m, sub.x.to_numpy(), sub.y.to_numpy())
        su = habits.setups().dropna(subset=["x", "y"]).copy()
        su["role"] = su.agent.map(lambda a: ROLES.get(a, "unknown"))
        su["zone"] = -1
        for m, idx in su.groupby("map").groups.items():
            sub = su.loc[idx]
            su.loc[idx, "zone"] = habits.assign_setup_zone(m, sub.x.to_numpy(), sub.y.to_numpy())
        self.frames = {"rounds": pr, "contacts": fc, "setups": su}
        self.by_player = {k: {pid: g for pid, g in df.groupby("player_id")} for k, df in self.frames.items()}
        # League counts per context, and the same counts per player (to exclude them).
        self.league: dict[str, dict] = {}
        self.own: dict[str, dict] = {}
        for name, (src, col, ctx) in HABITS.items():
            df = self.frames[src]
            keys = list(ctx) + [col]
            # Keys are always tuples, even for a single grouping column.
            self.league[name] = {
                (k if isinstance(k, tuple) else (k,)): v for k, v in df.groupby(keys).size().items()
            }
            self.own[name] = df.groupby(["player_id"] + keys).size().to_dict()
        self.values = {name: sorted(self.frames[src][col].dropna().unique()) for name, (src, col, _) in HABITS.items()}

    def side(self, src: str, pid: str, series: list[str]) -> pd.DataFrame:
        g = self.by_player[src].get(pid)
        return g[g.series_id.isin(series)] if g is not None else pd.DataFrame()

    def prior(self, name: str, ctx: tuple, pid: str) -> dict:
        """League distribution in this context, the player's own rounds removed, add-one smoothed."""
        vals = self.values[name]
        counts = {
            v: self.league[name].get(ctx + (v,), 0) - self.own[name].get((pid,) + ctx + (v,), 0) + 1
            for v in vals
        }
        total = sum(counts.values())
        return {v: c / total for v, c in counts.items()}


def gain(before: list, after: list, prior: dict, alpha: float) -> float:
    """Mean bits per after-round gained by predicting with the smoothed before-distribution."""
    c = Counter(before)
    n = len(before)
    total = 0.0
    for v in after:
        q = prior[v]
        p = (c.get(v, 0) + alpha * q) / (n + alpha)
        total += math.log2(p / q)
    return total / len(after)


def score_pair(t: Tables, p: Pair, alpha: float) -> list[dict]:
    base = {"kind": p.kind, "player_id": p.player_id, "gap_days": p.gap_days, "year": p.year, "group": p.group}
    ra, rb = t.side("rounds", p.player_id, p.a), t.side("rounds", p.player_id, p.b)
    if len(ra) < habits.MIN_ROUNDS or len(rb) < habits.MIN_ROUNDS:
        return []
    role_a = ra.role.value_counts().idxmax()
    role_b = rb.role.value_counts().idxmax()
    rows = []
    for name, (src, col, ctx) in HABITS.items():
        if "role" in ctx and role_a != role_b:
            continue  # role-specific habits are not comparable once the role changed
        a, b = t.side(src, p.player_id, p.a), t.side(src, p.player_id, p.b)
        contexts = sorted(set(map(tuple, a[[c for c in ctx if c != "role"]].values))) if "map" in ctx else [()]
        for c in contexts:
            sa, sb = a, b
            if c:
                sa, sb = a[a["map"] == c[0]], b[b["map"] == c[0]]
            need = habits.MIN_MAP_ROUNDS if "map" in ctx else habits.MIN_ROUNDS
            if len(sa) < need or len(sb) < need:
                continue
            key = tuple(c) + ((role_a,) if "role" in ctx else ())
            prior = t.prior(name, key, p.player_id)
            before, after = list(sa[col]), list(sb[col])
            top_a = Counter(before).most_common(1)[0][0]
            top_b = Counter(after).most_common(1)[0][0]
            rows.append({
                **base, "habit": name, "context": "/".join(map(str, c)),
                "gain": gain(before, after, prior, alpha),
                "hit": top_a == top_b,
                "prior_hit": max(prior, key=prior.get) == top_b,
                "n_after": len(after),
            })
    return rows


# --- statistics ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / den, (c + h) / den)


def mean_ci(x: pd.Series, players: pd.Series | None = None, reps: int = 20000,
            seed: int = 0) -> tuple[float, float, float]:
    """Mean with a bootstrap 95% interval. With players given, players are resampled, so the moves of one player
    stay together; without them each row counts as its own unit."""
    if len(x) == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    v = x.to_numpy()
    if players is None:
        boots = rng.choice(v, size=(reps, len(v)), replace=True).mean(axis=1)
    else:
        codes, names = pd.factorize(players)
        total, count = np.bincount(codes, weights=v), np.bincount(codes)
        drawn = rng.integers(0, len(names), size=(reps, len(names)))
        boots = total[drawn].sum(axis=1) / count[drawn].sum(axis=1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _gain(rows: pd.DataFrame) -> str:
    m, lo, hi = mean_ci(rows.gain, rows.player_id)
    return "-" if math.isnan(m) else f"{m:+.3f} ({lo:+.3f} to {hi:+.3f}; n={len(rows)})"


def _rate(s: pd.Series) -> str:
    k, n = int(s.sum()), len(s)
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k / n:.0%} ({lo:.0%}-{hi:.0%})"


def per_pair(df: pd.DataFrame) -> pd.DataFrame:
    """One value per (pair, habit): average over maps, so a player with many maps is not over-counted."""
    keys = ["kind", "player_id", "habit", "year", "group", "gap_days"]
    return df.groupby(keys, as_index=False).agg(gain=("gain", "mean"), hit=("hit", "mean"), prior_hit=("prior_hit", "mean"))


def summarise(df: pd.DataFrame, moves_filter, stays_filter) -> pd.DataFrame:
    pp = per_pair(df)
    rows = []
    for habit in HABITS:
        g = pp[pp.habit == habit]
        mv = g[(g.kind == "move") & moves_filter(g)]
        st = g[(g.kind == "stay") & stays_filter(g)]
        share = mv.gain.mean() / st.gain.mean() if len(mv) and len(st) and st.gain.mean() > 0 else math.nan
        rows.append({
            "Habit": habit,
            "Movers: gain over league (bits/round)": _gain(mv),
            "Stayers: gain over league": _gain(st),
            "Carryover share": "-" if math.isnan(share) else f"{share:.2f}",
            "Movers: same top value": _rate(mv.hit >= 0.5),
            "League guess right (movers)": _rate(mv.prior_hit >= 0.5),
        })
    return pd.DataFrame(rows)


def tune_alpha(t: Tables, ps: list[Pair]) -> tuple[int, dict]:
    tuning = [p for p in ps if p.year == "2025"]
    scores = {}
    for a in ALPHAS:
        df = pd.DataFrame([r for p in tuning for r in score_pair(t, p, a)])
        scores[a] = per_pair(df).gain.mean()
    return max(scores, key=scores.get), scores


def run() -> tuple[pd.DataFrame, int, dict]:
    t = Tables()
    ps = pairs()
    alpha, scores = tune_alpha(t, ps)
    df = pd.DataFrame([r for p in ps for r in score_pair(t, p, alpha)])
    df.to_parquet(config.CACHE_DIR / habits.DERIVED / "eval_rows.parquet", index=False)
    return df, alpha, scores


def write_results(df: pd.DataFrame, alpha: int, scores: dict) -> str:
    pp = per_pair(df)
    move_gap = pp[pp.kind == "move"].drop_duplicates("player_id").gap_days.median()
    stay_gap = pp[pp.kind == "stay"].drop_duplicates("player_id").gap_days.median()
    held = lambda g: g.year == "2026"  # noqa: E731
    sections = [
        ("Held-out: moves starting in 2026", held, held),
        ("Held-out, individual moves", lambda g: held(g) & ~g.group, held),
        ("Held-out, group moves (3+ teammates made the same switch)", lambda g: held(g) & g.group, held),
        ("Held-out, gap of 30 days or more on both sides", lambda g: held(g) & (g.gap_days >= 30),
         lambda g: held(g) & (g.gap_days >= 30)),
        ("Tuning set: moves starting in 2025", lambda g: g.year == "2025", lambda g: g.year == "2025"),
    ]
    lines = [
        "# Evaluation results",
        "",
        f"Generated by `python -m carryover.evaluate` on {datetime.now():%Y-%m-%d}. Aggregates only.",
        "",
        "Question: after a team change, does scouting a player's old team still tell a coach more than the league average does?",
        "",
        "- **Gain over league**: bits per round by which the player's old-side rounds (smoothed toward the league) predict their new-side rounds better than the league distribution for their role (and map) does. The player's own rounds are removed from the league distribution. 0 means no better than the league. Mean over players, bootstrap 95% interval that resamples players. The league distribution, the zones and the players' new matches come from the same two seasons, so the league reference also knows what happened later: a coach's own reference would know less.",
        "- **Stayers**: players who did not change teams, their stint split at its longest break.",
        "- **Carryover share** = movers' gain / stayers' gain. 1 means the habit is as useful after a move as without one.",
        "- **Same top value**: share of players whose most frequent value is the same on both sides (averaged over maps for zones). **League guess right**: the league's most frequent value equals the player's new top value.",
        "",
        f"Smoothing chosen on the 2025 tuning set: {alpha} pseudo-rounds (mean gain by candidate: "
        + ", ".join(f"{a}: {s:+.3f}" for a, s in scores.items()) + ").",
        f"Median gap between the two sides: {move_gap:.0f} days for moves, {stay_gap:.0f} days for stayers.",
        f"Thresholds: {habits.MIN_ROUNDS} rounds per side; {habits.MIN_MAP_ROUNDS} defense rounds per map for zones; "
        f"{habits.ZONES_PER_MAP} zones per map. Role-specific habits are skipped when the player's main role changed.",
        "",
    ]
    for title, fm, fs in sections:
        lines += [f"## {title}", "", summarise(df, fm, fs).to_markdown(index=False), ""]
    text = "\n".join(lines)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    df, alpha, scores = run()
    print(write_results(df, alpha, scores))


if __name__ == "__main__":
    main()


# --- trust badges for the scouting report ---------------------------------------------------

BADGES = {
    "holds": "Holds after a move",
    "partly": "Partly holds: confirm in their first matches",
    "rescout": "Re-scout: did not reliably survive a move",
    "not_personal": "Not a personal habit: set by role and map",
}


def badges(rows: pd.DataFrame | None = None, year: str = "2026") -> dict[str, dict]:
    """One badge per habit, from the held-out moves: movers' gain vs stayers' gain over the league."""
    if rows is None:
        rows = pd.read_parquet(config.CACHE_DIR / habits.DERIVED / "eval_rows.parquet")
    pp = per_pair(rows)
    pp = pp[pp.year == year]
    out = {}
    for habit in HABITS:
        mv = pp[(pp.habit == habit) & (pp.kind == "move")]
        st = pp[(pp.habit == habit) & (pp.kind == "stay")].gain
        m, lo, _ = mean_ci(mv.gain, mv.player_id)
        s = st.mean()
        share = m / s if s > 0 else math.nan
        if s < 0.02:
            key = "not_personal"
        elif lo > 0 and share >= 0.5:
            key = "holds"
        elif lo > 0:
            key = "partly"
        else:
            key = "rescout"
        out[habit] = {"badge": key, "text": BADGES[key], "share": share, "movers": len(mv), "stayers": len(st)}
    return out
