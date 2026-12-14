# Carryover

**Scout the players, not the roster.** Every new VALORANT roster has no shared history, so coaches scout each player from their old team. Carryover measures which of those habits actually followed players when they changed teams in 2025-2026 professional play, and builds a report for a new roster that shows only what has held up before.

Built for the Cloud9 x JetBrains: Sky's The Limit Hackathon 2026, Category 1 (VALORANT Tactical Scouting).

> Status: in development. Nothing below is a result yet. The evaluation design is in [docs/EVAL_PLAN.md](docs/EVAL_PLAN.md).

## Data

Official GRID esports data provided for the hackathon. The data is licensed for the hackathon only and is **not** in this repository. Clone it next to this project:

```bash
git clone --filter=blob:none --sparse https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git
cd stl-hackathon-2026-grid-starter
git sparse-checkout set meta val val-ability-supplements
```

Or point `STL_DATA_DIR` at an existing clone.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e .[dev]
pytest
```

## Compliance

`python tools/check_no_data.py` fails if any data file, extract or cache is tracked or staged in git. Run it before every commit.

## License

MIT, see [LICENSE](LICENSE). The GRID data keeps its own license.
