# AI workflow log

Raw material for the "Best AI-Powered Workflow Story" bonus. One row per task handed to an AI agent. Write it the same day; numbers only if measured.

Tools: PyCharm (All Products Pack) for editing, running, tests and git; JetBrains Air with Junie (JetBrains AI Ultimate, 35 credits a month) for scoped tasks; Claude Code (desktop app) for most of the build. Each row says which one did the work.

| Date | Tool (Air + Junie / Air + Claude Code / PyCharm feature) | Task given | What it produced | Kept / changed / rejected, and why | Time spent (measured) | Bug or issue caught |
|---|---|---|---|---|---|---|
| 2026-12-13 | Claude Code (desktop app), outside the IDE | Repository skeleton: config, data reader, data-compliance check and its test, evaluation plan | Skeleton files; 2 tests | Kept. One test assertion had the wrong expected order; fixed after the first run | [FILL] | Own test caught its own wrong expectation |
| 2026-12-13 | Junie in PyCharm (Air) | Tests for the zstd JSON Lines reader and for the settings lookup (environment variable over `.env`, relative path resolved from the repo root, default), with no real GRID data and without touching the real `.env` | `tests/test_feeds_and_config.py`, 53 lines, 4 tests; full suite 6 passed | Kept unchanged after review: uses `tmp_path`, patches `REPO_ROOT`, handles both zstd libraries | [FILL: minutes] / Air credits display still 35/35 after the task | None found; the relative-path test pins the behaviour that a run from another working directory would otherwise break |
| 2026-12-13 | Claude Code (desktop app), outside the IDE | Cache builder `src/carryover/cache.py`: one pass over each series, six Parquet tables (games, rounds, player rounds, position samples, kills, ability casts) | Module + CLI `python -m carryover.cache` | Changed after reading the data README: drop rolled-back maps, keep only games listed in the official metadata, use the supplement's interpolated cast position | [FILL] | Checked on 4 edge-case series (a two-session file, the invalidated series, a 2025 1 Hz series): cached round counts equal the official map scores for all 8 maps |
| 2026-12-13 | Junie in PyCharm (Air) | Tests for the cache parser on hand-built GRID-shaped events: side, agent and weapon at the end of the buy phase; no position sample after death; round winner and end time; rolled-back game tracking | `tests/test_cache_parser.py`, 139 lines, 4 tests; suite 10 passed | Kept unchanged after review. Still passing after the parser was changed to drop replayed round attempts | [FILL: minutes] / Air credits display still 35/35 after the task | None in the parser; the full-data check found a different bug (replayed rounds counted twice in 177 maps), fixed by Claude Code |
| 2026-12-13 | Claude Code (desktop app), outside the IDE | Full cache build on 857 series, then a check against official map scores (`tools/validate_cache.py`) | 42,501 rounds, 2.58 M measured-position actions, 1.51 M casts; 2,080 of 2,081 maps match the official score | Two fixes found by the check: voided rounds without a winner (30 series) and one series that ran out of memory (machine has 3.8 GB RAM; default now 2 workers). Remaining mismatch is a series GRID marked invalid | Full build 3 h 21 min with 4 workers; 31-series rebuild 2 min 22 s with 2 | Voided rounds counted as played |

## Screenshots and recordings to capture as we go

- [ ] Air agent widget with Junie and Claude Code both available
- [ ] A Junie session diff reviewed in the IDE before accepting
- [ ] The compliance check catching a data file
- [x] PyCharm run configurations (Build cache, Tests, Check no data), shared in `.idea/runConfigurations/`; harness configuration to add
