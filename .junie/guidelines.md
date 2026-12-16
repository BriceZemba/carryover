# Project guidelines for Junie

Carryover is a VALORANT scouting report for coaches, built from the GRID data provided for the Cloud9 x JetBrains
hackathon. Read `README.md` ("How it works") before changing code.

## Data rules (licence)

- Never commit GRID data or anything derived from it: `.zst`, `.jsonl`, Parquet, SQLite, DuckDB, copies of `meta/`,
  `series.csv`, or anything under `cache/` (gitignored). Tests must build their inputs by hand and never read the data.
- Run `python tools/check_no_data.py` before every commit. Never stage with `git add -A`; add the files you changed.
- The hosted site may contain aggregates only. `python tools/check_site.py` must pass on every build.

## Code

- Python 3.12, sources in `src/carryover/`, tests in `tests/` (pytest). Run them with `PYTHONPATH=src pytest` or the
  shared **Tests** run configuration.
- The coach page's JavaScript lives inside a normal Python string in `src/carryover/site.py` (not a raw string, not an
  f-string): every backslash in that JavaScript must be written twice (`\\d`, `\\[`), or Python turns it into a
  warning or a different character. Check with `python -W error::SyntaxWarning -c "import ast; ast.parse(open('src/carryover/site.py', encoding='utf-8').read())"`.
- The page may not load any JavaScript file but its own inline script; `web/api/ask.js` is the only function served.
- JavaScript tests use `node:test` and `node:assert` only, in `web/tests/`, run with `node --test web/tests/*.test.js`.
- No network calls and no real AI API calls in tests.

## Working style

- Keep changes small and inside the files the task names. If a task needs a file it does not name, say so.
- If a test reveals a bug outside the task, keep the test, mark it as an expected failure and describe the bug in the
  summary instead of fixing it.
- End every task by running pytest and the JavaScript tests, and report both results.
- User-facing text on the site is in clear English.
