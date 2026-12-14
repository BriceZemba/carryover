"""Compliance gate: fail if any GRID data file, extract or cache is tracked or staged in git.

Run before every commit and push:  python tools/check_no_data.py
"""

from __future__ import annotations

import re
import subprocess
import sys

FORBIDDEN = re.compile(
    r"(\.zst|\.jsonl|\.parquet|\.sqlite3?|\.duckdb)$"
    r"|(^|/)stl-hackathon-2026-grid-starter(/|$)"
    r"|(^|/)(cache|data_local|meta)/"
    r"|(^|/)series\.csv$",
    re.IGNORECASE,
)


def tracked_and_staged() -> list[str]:
    files: set[str] = set()
    for args in (["ls-files"], ["diff", "--cached", "--name-only"]):
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
        files.update(line.strip() for line in out.splitlines() if line.strip())
    return sorted(files)


def violations(paths: list[str]) -> list[str]:
    return [p for p in paths if FORBIDDEN.search(p.replace("\\", "/"))]


def main() -> int:
    bad = violations(tracked_and_staged())
    if bad:
        print("Licensed GRID data must not be committed. Remove these from git:")
        for p in bad:
            print("  ", p)
        return 1
    print("OK: no GRID data tracked or staged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
