# All tests were green, and the number was wrong

**What 27 Junie tasks in PyCharm taught me while building [Carryover](README.md)**, a VALORANT scouting report for coaches whose next opponent has just changed players. ([Live demo](https://carryover-ten.vercel.app))

On 19 December, Junie finished a 2 h 32 min task. All 138 Python tests passed. One of them, written by Junie, said this:

```python
assert classify(25, 10000) == "pistol"
```

Round 25 is the first round of overtime, and it is not a pistol round: every player gets the same credits and can buy in full. The code was wrong, the test agreed with it, and both did exactly what the task asked. The task text said "pistol (the first round of each half **and of overtime**)".

Junie had not made a mistake. The request had.

## The short version

- **Where it made me faster:** in seven days, 16 to 22 December, Junie delivered 16 code changes. The 16 tests of the AI assistant, in Python and JavaScript, took it 6 min 23 s.
- **The prompt that worked:** it asked for the block, and for a test that stops the block from saying anything the page does not prove. [See the task](#one-task-from-the-prompt-to-the-page)
- **The bug an agent caught:** a test by Junie showed that the report ordered agents using set-ups it no longer displayed. [See how](#start-with-tests-then-hand-over-the-code)
- **The change that was rejected:** a hand-written minifier, added to get under a size limit. [See why](#three-things-the-review-caught)

## In numbers

| | |
|---|---|
| Junie tasks, 13 to 22 December | 27: 10 for tests only, 16 code changes, 1 setup check in a fresh clone |
| Agent time, as displayed by Junie | about 34 h; half of the tasks took 18 minutes or less |
| Tests written by Junie | 259 of 299 |
| Code changes corrected after review | 11 of 16, including all of the last 8 |

## The loop

```mermaid
flowchart LR
  A["Task file<br/>scope, files, rules, tests"] --> B["Junie in PyCharm<br/>code and tests"]
  B --> C["Run configurations<br/>Tests, Check no data"]
  C --> D["Review of the diff<br/>figures recounted from the data"]
  D -->|"fix, plus a test"| C
  D --> E["Commit and push<br/>then CI runs every test"]
```

- **Who does what.** I chose what to build and what to drop, ran each Junie task from the JetBrains Air plugin in PyCharm, and committed the result. Claude Code wrote the task files, reviewed the diffs and wrote most of the first version, before 16 December.
- **Context.** Junie reads [`.junie/guidelines.md`](.junie/guidelines.md) first: never touch the licensed data, stay inside the files the task names, end by running both test suites. The task file adds the rules of that one change and how to check it.
- **Review.** Green tests are where the review starts. Each step, with what was kept or fixed, is a row in [AI_WORKLOG.md](AI_WORKLOG.md).

![A Junie task in JetBrains Air: the request for tests of the team-change detection, and Junie's summary](docs/images/junie_task.png)

*One of the first tasks: tests on hand-made files, with no real match data.*

## One task, from the prompt to the page

A coach with little time should not have to scroll to find the main points. On 21 December, the task was a "Game plan" at the top of each report. This is how the prompt began, and the test it asked for:

> Add a "Game plan" block at the top of each report: 5 or 6 lines a coach can read in 30 seconds, each taken by a fixed rule from a section below, with its counts and a link to that section.
>
> [...] a test that each game-plan figure string is also found in its section's text (no line may say something its section does not).

**What Junie delivered** in 1 h 49 min: the rules, the block, its links and 11 new tests, in one commit ([a8a263d](https://github.com/BriceZemba/carryover/commit/a8a263d)). The test from the prompt is `test_gameplan_figures_are_all_reused_in_their_linked_section`, and it still runs on every push.

**What the review changed** the same afternoon ([a58be5a](https://github.com/BriceZemba/carryover/commit/a58be5a)): no line may rest on a handful of rounds, and the wording got shorter.

![The Game plan block on a report: five lines, each with its counts and a link to the section that proves it](docs/images/game_plan_block.png)

*The block today, on the report of Cloud9 GC attacking Lotus ([open it](https://carryover-ten.vercel.app/r/team-3429-lotus-attack.html)).*

Why it worked: the prompt said what the page may **not** do, and turned that into a test.

## Start with tests, then hand over the code

In its first ten tasks, Junie only wrote tests for code it had not written. It paid off twice.

- **It found bugs in the existing code.** The later test tasks carried one rule. This is how the prompt of 16 December put it:

  > If a test reveals a real bug, keep the test, mark it with `pytest.mark.xfail(reason="...")`, and describe the bug in your summary instead of fixing it.

  A test from that task showed that the report ordered agents using set-ups it had already dropped from the page ([7832e6e](https://github.com/BriceZemba/carryover/commit/7832e6e)). A test from the day before had found a legend with no explanation on hover.
- **It protected the code from later changes.** A new field in one class broke two of Junie's tests at once. The source was fixed and the tests were left alone.

From 16 December, Junie wrote the features too: the lineups, the "their own" rule, first duels, retakes, the site calls.

## Three things the review caught

| What happened | Where it came from | What was done |
|---|---|---|
| Overtime rounds counted as pistol rounds | The task text | Rule and test corrected ([949db2c](https://github.com/BriceZemba/carryover/commit/949db2c)) |
| A page went over its 200 KB limit, so Junie wrote its own HTML and CSS minifier. It removed spaces that can change what a CSS selector means | A limit the task did not mention | Minifier removed, and that page got its own limit ([8c7d576](https://github.com/BriceZemba/carryover/commit/8c7d576)) |
| Rounds with nobody left alive were missing from an average, which made it too high | The code | They now count as zero, with a test ([24cb596](https://github.com/BriceZemba/carryover/commit/24cb596)) |

None of these broke a test. They were found by reading the diff, or by counting the same figure a second way, straight from the data.

## What PyCharm did

Every step of the project is a shared run configuration in `.idea/runConfigurations/`: building the cache, the backtest, the site, the tests and two guards against publishing match data. Anyone who opens the project gets the same ten.

![PyCharm: the Tests run configuration in late December, 248 Python tests passed (261 today)](docs/images/pycharm_tests.png)

The Git log then shows each Junie task as one commit, usually followed by its review fixes.

![PyCharm Git log: the game plan commit by Junie, followed by its review fixes](docs/images/pycharm_git_log.png)

## What I would do differently

1. **Review the request before the code.** A wrong rule in the task becomes wrong code and a test that defends it.
2. **Ask for one hand-checked example per figure**, counted from the raw data and not from the new code.
3. **Give smaller tasks.** The longest one shows 12 h 38 min on Junie's display, and all of the last eight, each over an hour, needed corrections.
4. **Keep credits for the end.** The display still read 35 of 35 after each of the first eight tasks, and the credits ran out on 22 December, during the last one. Its code and tests were complete, but I stopped adding features that day. A cost shown per task would have helped me plan.

## Check it yourself

- Every AI-assisted coding step, with what was kept, changed or rejected: [AI_WORKLOG.md](AI_WORKLOG.md)
- Commits marked "(Junie)" in the [history](https://github.com/BriceZemba/carryover/commits/main)
- The tests need no match data: `pip install -e ".[dev]"`, then `pytest`
