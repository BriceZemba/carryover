"""Map geometry without map art: callout names, minimap orientation and a floor plan drawn from positions.

GRID positions are in game units, the same units as the community callout list in
data/callouts.json (see tools/fetch_callouts.py). That gives:
  - to_minimap(): the standard minimap orientation coaches know (attackers and sites where they expect them)
  - callout(): the nearest named location, e.g. "B Main"
  - floor_plan(): where players have stood, binned on the minimap grid; drawn in grey it shows the map's layout
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, habits

CALLOUTS = Path(__file__).with_name("data") / "callouts.json"
GRID = 256  # floor plan resolution, cells per minimap side


@lru_cache(maxsize=1)
def _maps() -> dict:
    return json.loads(CALLOUTS.read_text(encoding="utf-8"))["maps"]


def known(map_name: str) -> bool:
    return map_name in _maps()


def to_minimap(map_name: str, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Game units to minimap coordinates in [0, 1], u to the right and v downward."""
    m = _maps()[map_name]
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    u = y * m["x_multiplier"] + m["x_scalar_to_add"]
    v = x * m["y_multiplier"] + m["y_scalar_to_add"]
    return u, v


def callout_name(c: dict) -> str:
    sup, reg = c["super_region"], c["region"]
    if sup.endswith("Side"):
        return f"{sup.split()[0]} {reg}"  # "Attacker Spawn", "Defender Water"
    return f"{sup} {reg}" if reg != "Site" else f"{sup} Site"


def callouts(map_name: str) -> list[dict]:
    return [{**c, "name": callout_name(c)} for c in _maps()[map_name]["callouts"]]


def callout(map_name: str, x: float, y: float, toward: bool = False) -> str:
    """Nearest named location to a game position; with toward=True, also the next one ("C Site, toward C Link")."""
    cs = callouts(map_name)
    order = np.argsort([(c["x"] - x) ** 2 + (c["y"] - y) ** 2 for c in cs])
    first = cs[int(order[0])]["name"]
    if not toward:
        return first
    second = next(cs[int(i)]["name"] for i in order[1:] if cs[int(i)]["name"] != first)
    return f"{first}, toward {second}"


def floor_plan(map_name: str) -> pd.DataFrame:
    """Cells of the minimap grid where players stood (sampled positions and ability casts), with counts."""
    path = habits._derived_path("floor_plan")
    if not path.exists():
        games = habits.player_rounds()[["series_id", "game_id", "map"]].drop_duplicates()
        con = habits._con()
        con.register("games", games)
        pts = con.sql(f"""
            select g.map, s.x, s.y from {habits._src('samples')} s join games g using (series_id, game_id)
             where s.lag = 0 or s.lag is null
            union all
            select g.map, c.x, c.y from {habits._src('casts')} c join games g using (series_id, game_id)
             where c.quality = 'ok'
        """).df().dropna()
        frames = []
        for m, g in pts.groupby("map"):
            if not known(m):
                continue
            u, v = to_minimap(m, g.x.to_numpy(), g.y.to_numpy())
            cell = pd.DataFrame({"i": np.floor(u * GRID), "j": np.floor(v * GRID)})
            cell = cell[(cell.i >= 0) & (cell.i < GRID) & (cell.j >= 0) & (cell.j < GRID)]
            cnt = cell.value_counts().rename("n").reset_index()
            cnt["map"] = m
            frames.append(cnt)
        pd.concat(frames).astype({"i": int, "j": int}).to_parquet(path, index=False)
    fp = pd.read_parquet(path)
    return fp[fp["map"] == map_name]


def floor_mask(map_name: str, min_count: int | None = None) -> np.ndarray:
    """Walkable area as a clean boolean grid (GRID x GRID, indexed [j, i]): stray cells dropped, small gaps closed.

    Maps with fewer positions on record keep every visited cell and close wider gaps, so their corridors stay whole."""
    from scipy import ndimage

    fp = floor_plan(map_name)
    sparse = fp.n.sum() < 120_000
    if min_count is None:
        min_count = 1 if sparse else 3
    fp = fp[fp.n >= min_count]
    m = np.zeros((GRID, GRID), dtype=bool)
    m[fp.j.to_numpy(), fp.i.to_numpy()] = True
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)), iterations=2 if sparse else 1)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes >= 40))
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(holes, lab, range(1, n + 1))
        m |= np.isin(lab, 1 + np.flatnonzero(sizes < 6))
    return m


def floor_png(map_name: str, fill: str, edge: str, scale: int = 8) -> tuple[bytes, tuple[int, int, int, int]]:
    """Floor plan as a smooth PNG (transparent background) and its bounding box in grid cells (x, y, w, h)."""
    import io

    from PIL import Image
    from scipy import ndimage

    m = floor_mask(map_name)
    js, is_ = np.nonzero(m)
    pad = 4
    j0, j1 = max(js.min() - pad, 0), min(js.max() + pad + 1, GRID)
    i0, i1 = max(is_.min() - pad, 0), min(is_.max() + pad + 1, GRID)
    crop = m[j0:j1, i0:i1].astype(float)
    big = ndimage.zoom(crop, scale, order=1)
    big = ndimage.gaussian_filter(big, sigma=scale * 0.45)
    inside = big > 0.5
    rim = inside & ~ndimage.binary_erosion(inside, iterations=max(1, scale // 4))

    def rgb(h: str) -> tuple[int, int, int]:
        return tuple(int(h[k:k + 2], 16) for k in (1, 3, 5))

    img = np.zeros(inside.shape + (4,), dtype=np.uint8)
    img[inside] = (*rgb(fill), 255)
    img[rim] = (*rgb(edge), 255)
    out = Image.fromarray(img, "RGBA")
    out = out.resize((out.width // 2, out.height // 2), Image.LANCZOS)  # anti-aliased edges
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), (int(i0), int(j0), int(i1 - i0), int(j1 - j0))


if __name__ == "__main__":
    print(config.CACHE_DIR)
    for m in ("lotus", "haven"):
        fp = floor_plan(m)
        print(m, len(fp), "cells; callout of A site centre:", callout(m, 7702, 5984))
