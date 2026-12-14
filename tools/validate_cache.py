"""Check the cache against the official results: for every map, cached rounds must equal the final score.

Run after building the cache:  python tools/validate_cache.py
Prints the match rate and every map that does not match, with the reason when known.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from carryover import cache, config  # noqa: E402


def main() -> int:
    meta = pd.read_csv(config.META_DIR / "games.csv", dtype=str)
    meta = meta[meta.title == "val"].copy()
    meta["official_rounds"] = meta.team1_score.astype(int) + meta.team2_score.astype(int)

    rounds = cache.load("rounds")
    cached = rounds.groupby("game_id").size().rename("cached_rounds")
    table = meta.set_index("game_id").join(cached)
    table["cached_rounds"] = table["cached_rounds"].fillna(0).astype(int)
    ok = table.cached_rounds == table.official_rounds

    print(f"Maps in the official metadata: {len(table)}")
    print(f"Maps whose cached rounds equal the official score: {ok.sum()} ({ok.mean():.1%})")
    bad = table[~ok]
    if len(bad):
        print("\nMaps that do not match:")
        cols = ["series_id", "map", "session_valid", "official_rounds", "cached_rounds"]
        print(bad[cols].to_string())
        invalid = (bad.session_valid == "False").sum()
        print(f"\n{invalid} of them belong to series that GRID marked invalid.")
    return 0 if ok.mean() >= 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
