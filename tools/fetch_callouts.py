"""Fetch map callout names and minimap orientation for VALORANT maps.

Source: the community valorant-api.com /v1/maps endpoint. Only numbers and names are kept
(callout name, position in game units, and the four numbers that map game units onto the
standard minimap orientation). No images are downloaded. GRID positions use the same game
units, so callouts give readable labels such as "B Main" for any GRID position.

Usage:  python tools/fetch_callouts.py
"""

import json
import urllib.request
from pathlib import Path

URL = "https://valorant-api.com/v1/maps"
OUT = Path(__file__).resolve().parents[1] / "src" / "carryover" / "data" / "callouts.json"


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "carryover-hackathon-tool"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)["data"]
    out = {}
    for m in data:
        if not m.get("xMultiplier") or not m.get("callouts"):
            continue
        out[m["displayName"].lower()] = {
            "x_multiplier": m["xMultiplier"],
            "y_multiplier": m["yMultiplier"],
            "x_scalar_to_add": m["xScalarToAdd"],
            "y_scalar_to_add": m["yScalarToAdd"],
            "callouts": [
                {
                    "region": c["regionName"],
                    "super_region": c["superRegionName"],
                    "x": round(c["location"]["x"]),
                    "y": round(c["location"]["y"]),
                }
                for c in m["callouts"]
            ],
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": URL, "maps": out}, indent=1), encoding="utf-8")
    print(f"{len(out)} maps written to {OUT}")


if __name__ == "__main__":
    main()
