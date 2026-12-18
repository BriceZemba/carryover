"""Check the hosted site bundle before it is deployed: aggregates only.

Fails when the bundle in cache/site/ contains
  - a file type other than the page, image and config types the site uses,
  - any data file type (zst, jsonl, parquet, csv, sqlite, duckdb),
  - a report that draws more shapes than its set-ups and aggregate lineups need (a sign that individual casts were drawn),
  - tooltip data with fields other than the aggregate ones the report writes,
  - a report's assistant file (r/<slug>.json) with anything but its title and plain text lines,
  - code other than the assistant's one serverless function.

Usage:  python tools/check_site.py [site folder]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carryover import config  # noqa: E402

ALLOWED = {".html", ".png", ".txt", ".json"}
FUNCTIONS = {"api/ask.js"}  # the only code allowed besides the pages; it holds no data, keys come from the host
FACT_KEYS = {"title", "lines"}
TOOLTIP_KEYS = {"t", "l", "s", "w", "p"}
MAX_SHAPES_PER_SPOT = 4   # halo, disc or ring, anchor; leader lines are <line>
MAX_BYTES = 200_000       # a report holds a few dozen set-ups, never event lists
INDEX_MAX_BYTES = 400_000  # the coach page carries the menu of every report: names, slugs and counts


def problems(root: Path) -> list[str]:
    out = []
    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        return [f"{root}: empty or missing"]
    for p in files:
        rel = p.relative_to(root).as_posix()
        if p.suffix.lower() not in ALLOWED and rel not in FUNCTIONS:
            out.append(f"{rel}: file type not allowed in the site")
        limit = INDEX_MAX_BYTES if rel == "index.html" else MAX_BYTES
        if p.stat().st_size > limit and p.suffix != ".png":
            out.append(f"{rel}: {p.stat().st_size} bytes, larger than any report should be")
        if not rel.startswith("r/"):
            continue
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            d = json.loads(text)
            if not isinstance(d, dict) or set(d) != FACT_KEYS or not isinstance(d["lines"], list) \
                    or not all(isinstance(x, str) for x in d["lines"]):
                out.append(f"{rel}: assistant file must hold only a title and text lines")
            elif any(re.search(r"\b(x|y|vx|vy)\s*[=:]\s*-?\d", x) for x in d["lines"]):
                out.append(f"{rel}: assistant file holds coordinates")
            continue
        spots = len(re.findall(r'<g class="spot ', text))
        lineup_starts = len(re.findall(r'<g class="lineup ', text))
        lineup_groups = re.findall(r'<g class="lineup [^"]+" data-ln="\d+">(.*?)</g>', text, re.S)
        if len(lineup_groups) != lineup_starts:
            out.append(f"{rel}: malformed lineup marker group")
        for i, group in enumerate(lineup_groups, 1):
            centres = len(re.findall(r"<circle ", group))
            directions = len(re.findall(r"<line ", group))
            if centres != 1 or directions != 1:
                out.append(f"{rel}: lineup {i} has {centres} centres and {directions} directions")
        circles = len(re.findall(r"<circle ", text))
        if circles > spots * MAX_SHAPES_PER_SPOT + lineup_starts:
            out.append(f"{rel}: {circles} circles for {spots} set-ups and {lineup_starts} lineups")
        m = re.search(r'<script type="application/json" id="tipdata">(.*?)</script>', text, re.S)
        if m:
            for k, v in json.loads(m.group(1)).items():
                if set(v) - TOOLTIP_KEYS:
                    out.append(f"{rel}: tooltip {k} has fields {sorted(set(v) - TOOLTIP_KEYS)}")
    return out


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else config.CACHE_DIR / "site"
    found = problems(root)
    for f in found:
        print("FAIL", f)
    n = sum(1 for _ in root.glob("r/*.html"))
    print(f"{'FAILED' if found else 'OK'}: {n} reports checked in {root}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
