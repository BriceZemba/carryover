"""Stream GRID JSON Lines files compressed with zstd, one envelope at a time."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

try:  # Python 3.14+
    from compression import zstd as _zstd  # type: ignore[import-not-found]

    def _open(path: Path):
        return _zstd.open(path, "rt", encoding="utf-8")

except ImportError:  # Python 3.12 / 3.13
    import zstandard as _zstd

    def _open(path: Path):
        return _zstd.open(path, "rt", encoding="utf-8")


def read_jsonl_zst(path: Path) -> Iterator[dict]:
    """Yield one decoded JSON object per line without loading the file into memory."""
    with _open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
