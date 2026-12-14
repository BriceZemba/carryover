"""Command-line report: what a player's habits looked like before and after a team change.

Usage:
  python -m carryover.report --player sarie
  python -m carryover.report --list            # every move in the data
"""

from __future__ import annotations

import argparse
import sys

from . import habits
from .moves import ROLES, moves

# Which measured habit each row of the comparison belongs to (see eval/results.md).
TRUST_KEY = {"H1": "H1 main role", "H2": "H2 agent", "H3": "H3 defensive zone", "H5": "H5 Operator at end of buy phase"}


def _trust() -> dict[str, str]:
    try:
        from .evaluate import badges
        return {k: badges()[v]["text"] for k, v in TRUST_KEY.items()}
    except (FileNotFoundError, KeyError):
        return {}


def _fmt(h: habits.Habit | None) -> str:
    if h is None:
        return "-"
    return f"{h.value} {h.share:.0%} (n={h.n})"


def print_move(m) -> None:
    kind = "group move" if m.group else "individual move"
    print(f"\n{m.player_name}: {m.before.team_name} -> {m.after.team_name} ({kind})")
    print(
        f"  before: {len(m.before.series)} series, {m.before.first[:10]} to {m.before.last[:10]}"
        f" | after: {len(m.after.series)} series from {m.after.first[:10]} | gap {m.gap_days} days"
    )
    rows = habits.compare(m)
    width = max(len(r.habit) for r in rows)
    print(f"\n  {'habit':<{width}}  {'before':<34} {'after':<34} verdict")
    for r in rows:
        print(f"  {r.habit:<{width}}  {_fmt(r.before):<34} {_fmt(r.after):<34} {r.verdict}")
    trust = _trust()
    if trust:
        print("\n  How far each kind of habit can be trusted after a move (2026 moves, held out):")
        for key, text in trust.items():
            print(f"    {TRUST_KEY[key]:<34} {text}")

    # The league prior: what a coach would guess about defensive zones without scouting.
    role = rows and next((r.before.value for r in rows if r.habit == "H1 main role" and r.before), None)
    if role and role in set(ROLES.values()):
        print(f"\n  Without scouting (most common zone for a {role} on defense):")
        for r in rows:
            if r.habit.startswith("H3") and r.after is not None:
                m_name = r.habit.split(" on ")[1]
                label, share = habits.league_prior(m_name, role)
                print(f"    {m_name:<10} {label} ({share:.0%} of {role} first contacts)")
    print(
        f"\n  Guards: a habit needs {habits.MIN_ROUNDS} rounds ({habits.MIN_MAP_ROUNDS} per map for"
        " defensive zones) on each side of the move; zones come from positions measured at the"
        " moment of damage only."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", help="player name (case-insensitive)")
    ap.add_argument("--list", action="store_true", help="list every move")
    args = ap.parse_args(argv)
    all_moves = moves()
    if args.list or not args.player:
        for m in sorted(all_moves, key=lambda m: m.after.first):
            print(
                f"{m.after.first[:10]}  {m.player_name:<16} {m.before.team_name} -> {m.after.team_name}"
                f"  ({len(m.before.series)}/{len(m.after.series)} series{', group' if m.group else ''})"
            )
        return 0
    mine = [m for m in all_moves if m.player_name.lower() == args.player.lower()]
    if not mine:
        print(f"No team change with at least 3 series on each side for '{args.player}'.")
        return 1
    for m in mine:
        print_move(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
