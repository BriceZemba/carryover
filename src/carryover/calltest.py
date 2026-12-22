"""How far the site calls hold up: choose them on a team's earlier matches on a map, count them on its later ones.

For each team and map with at least MIN_SERIES series of attack rounds, the series are sorted by date and split in two
halves. Calls are chosen on the first half with the report's rule (utility.site_calls), the league counts coming only
from other teams' matches played before the second half starts. They are then counted on the second half: how often
the called site followed the signal, against how often that site was planted in all of the team's later rounds.

Run: PYTHONPATH=src python -m carryover.calltest   (writes eval/site_calls.md; reads the cache, never the network)
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from . import habits, maps, utility

MIN_SERIES = 4  # series on a map before a team's calls are tested (two for choosing, two for checking at least)
LATER_MIN = 5  # later rounds with the signal before a call counts in the "beat the base" figure
BEAT_BY = 0.10  # a call beats the base when its later share is this much above the site's later base share
OUT = Path(__file__).resolve().parents[2] / "eval" / "site_calls.md"
KINDS = ("position", "utility")


def split_series(dates: dict[str, str]) -> tuple[list[str], list[str], str]:
    """Series sorted by date (then id): the first half, the second half, and the date the second half starts."""
    ordered = sorted(dates, key=lambda series: (str(dates[series]), str(series)))
    half = len(ordered) // 2
    return ordered[:half], ordered[half:], str(dates[ordered[half]])


def evaluate_calls(calls: list[dict], later_outcomes: pd.DataFrame, later_signals: pd.DataFrame) -> list[dict]:
    """For each call chosen earlier: later rounds with the signal, how many ended at its site, and the site's base."""
    total = len(later_outcomes)
    base = utility.plant_base(later_outcomes)
    later = utility.signal_counts(later_outcomes, later_signals)
    rows = []
    for call in calls:
        seen = later.get(call["signal"], {"rounds": 0, "plants": {}})
        rows.append({"signal": call["signal"], "kind": call["kind"], "zone": call["zone"],
                     "share": call["share"], "expected": call["expected"],
                     "later_rounds": seen["rounds"], "later_hits": seen["plants"].get(call["zone"], 0),
                     "later_total": total, "later_base_hits": base.get(call["zone"], 0),
                     "later_base": base.get(call["zone"], 0) / total if total else 0.0})
    return rows


def team_map_rows(map_name: str, team_id: str, outcomes: pd.DataFrame, signals: pd.DataFrame) -> list[dict]:
    """Choose calls on the first half of one team's series on a map, and count them on the second half."""
    mine = outcomes[outcomes.team_id == team_id]
    dates = mine.drop_duplicates("series_id").set_index("series_id").date.to_dict()
    if len(dates) < MIN_SERIES:
        return []
    first, second, start = split_series(dates)
    own_first = mine[mine.series_id.isin(first)]
    own_second = mine[mine.series_id.isin(second)]
    league = outcomes[(outcomes.team_id != team_id) & (outcomes.date < start)]
    keys = ["series_id", "game_id", "round", "team_id"]

    def signals_for(rounds: pd.DataFrame) -> pd.DataFrame:
        return signals.merge(rounds[keys], on=keys, how="inner") if not rounds.empty else signals.iloc[0:0]

    calls = utility.site_calls(own_first, signals_for(own_first), league, signals_for(league))["calls"]
    rows = evaluate_calls(calls, own_second, signals_for(own_second))
    return [{**row, "map": map_name, "team_id": team_id, "first": len(first), "second": len(second)} for row in rows]


def map_rounds(map_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every team's attack rounds on a map with plant zone and date, and the signals seen in them."""
    rounds = utility.team_rounds(map_name)
    rounds = rounds[rounds.side == "attacker"].copy() if not rounds.empty else rounds
    if rounds.empty:
        return pd.DataFrame(), pd.DataFrame()
    rounds["date"] = rounds.series_id.astype(str).map(utility.series_dates())
    rounds = rounds.dropna(subset=["date"])
    samples = {t: utility.side_samples(map_name, t, "attacker") for t in utility.SIGNAL_TIMES}
    outcomes, signals = utility.site_signals(rounds, utility.plant_actions(map_name), samples,
                                             utility.all_casts(map_name, "attacker"), map_name)
    return outcomes, signals


def summarize(rows: pd.DataFrame) -> dict[str, dict]:
    """Pooled later results per kind of call."""
    out = {}
    for kind in KINDS:
        part = rows[rows.kind == kind] if not rows.empty else rows
        seen = part[part.later_rounds > 0] if not part.empty else part
        n = int(seen.later_rounds.sum()) if not seen.empty else 0
        hits = int(seen.later_hits.sum()) if not seen.empty else 0
        base = float((seen.later_base * seen.later_rounds).sum() / n) if n else 0.0
        enough = part[part.later_rounds >= LATER_MIN] if not part.empty else part
        beat = int(((enough.later_hits / enough.later_rounds) - enough.later_base >= BEAT_BY - 1e-9).sum()) \
            if not enough.empty else 0
        out[kind] = {"calls": len(part), "seen_later": len(seen), "rounds": n, "hits": hits,
                     "share": hits / n if n else 0.0, "base": base,
                     "raw": float(part.share.mean()) if not part.empty else 0.0,
                     "expected": float(part.expected.mean()) if not part.empty else 0.0,
                     "enough": len(enough), "beat": beat,
                     "teams": int(part[["map", "team_id"]].drop_duplicates().shape[0]) if not part.empty else 0}
    return out


def write(summary: dict[str, dict], tested: int, rows: pd.DataFrame, path: Path = OUT) -> str:
    lines = ["# Site calls: chosen on earlier matches, counted on later ones", "",
             "Generated by `python -m carryover.calltest`. For each team and map with at least "
             f"{MIN_SERIES} series of attack rounds, the series are sorted by date and split in two halves. Calls are "
             "chosen on the first half with the report's rule (a signal seen in at least "
             f"{utility.CALL_MIN_ROUNDS} rounds, its site planted in at least {utility.CALL_MIN_SHARE:.0%} of them and "
             f"{utility.CALL_MIN_LIFT * 100:.0f} points more than in all the team's rounds; best position and best utility "
             "call per site), with league counts only from other teams' matches before the second half starts. Each call "
             "is then counted on the second half. All attack rounds count, no-plant rounds included.", "",
             f"Team-maps tested: {tested}.", "",
             "| | Position calls | Utility calls |", "|---|---:|---:|"]
    p, u = summary["position"], summary["utility"]

    def row(label: str, key) -> None:
        lines.append(f"| {label} | {key(p)} | {key(u)} |")

    row("Calls chosen on the first half", lambda d: f"{d['calls']} (on {d['teams']} team-maps)")
    row("Calls seen again in the second half", lambda d: str(d["seen_later"]))
    row("Second-half rounds with the signal", lambda d: str(d["rounds"]))
    row("The called site followed", lambda d: f"{d['hits']} of {d['rounds']} ({d['share']:.0%})")
    row("Same site in all of the team's second-half rounds (base, weighted like the line above)",
        lambda d: f"{d['base']:.0%}")
    row("Mean first-half share of the calls (raw)", lambda d: f"{d['raw']:.0%}")
    row("Mean first-half expected share", lambda d: f"{d['expected']:.0%}")
    row(f"Calls seen in {LATER_MIN}+ later rounds that beat the base by {BEAT_BY * 100:.0f} points or more",
        lambda d: f"{d['beat']} of {d['enough']}")
    lines += ["", "The base is the share of the team's second-half attack rounds that ended with a plant at the called "
              "site, whatever the signal, weighted by each call's later rounds with the signal. These are patterns in "
              "a team's own matches, not causes.", ""]
    if not rows.empty:
        per_map = rows.groupby(["map", "kind"]).agg(calls=("signal", "size"), rounds=("later_rounds", "sum"),
                                                     hits=("later_hits", "sum")).reset_index()
        lines += ["## By map", "", "| Map | Kind | Calls | Followed in later rounds |", "|---|---|---:|---:|"]
        for r in per_map.itertuples():
            share = f" ({r.hits / r.rounds:.0%})" if r.rounds else ""
            lines.append(f"| {r.map} | {r.kind} | {r.calls} | {r.hits} of {r.rounds}{share} |")
        lines.append("")
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    started = time.time()
    pr = habits.player_rounds()
    map_names = sorted(m for m in pr["map"].dropna().unique() if maps.known(m))
    rows, tested = [], 0
    for map_name in map_names:
        outcomes, signals = map_rounds(map_name)
        if outcomes.empty:
            continue
        counts = outcomes.groupby("team_id").series_id.nunique()
        for team_id in sorted(counts[counts >= MIN_SERIES].index):
            tested += 1
            rows.extend(team_map_rows(map_name, team_id, outcomes, signals))
        print(f"{map_name}: {int((counts >= MIN_SERIES).sum())} team-maps, {time.time() - started:.0f} s")
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    print(write(summary, tested, frame))


if __name__ == "__main__":
    main()
