# Evaluation method

The plan was written on 2026-12-13, before any habit extractor existed. This version describes the method as implemented. Results are not copied here, so they cannot drift: they are generated into [`eval/results.md`](../eval/results.md) (habits after a team change) and [`eval/report_backtest.md`](../eval/report_backtest.md) (the scouting report on reshuffled rosters).

## The question

When a VALORANT pro changes teams, which of their habits can a coach still plan around? And does a scouting report built from the players' history tell a coach more about a new roster than knowing the league does?

## Data

- Official GRID data for the hackathon: 857 VALORANT series, 2,081 games, 2025-2026 (VCT Americas 2025, Masters Toronto 2025, Game Changers 2025-2026). Read from a local clone of the official data repository; never committed.
- The cache keeps only played games, drops rolled-back games and voided rounds, and keeps the last attempt of a replayed round. Rounds per game match the official score in 2,080 of 2,081 games (`tools/validate_cache.py`); the exception is a series GRID itself marks invalid.
- Position accuracy, measured on 60 random series (97,794 ability casts compared with the supplement's interpolated position): a position read at the event itself is off by 0.8 m (median; 3.8 m at the 90th percentile). A position carried over from an earlier event is much worse: 1.5 m under 1 s, 4.7 m at 1-2 s, 7.5 m at 2-4 s, 12.8 m at 4-8 s (5 Hz series; full table in `eval/position_accuracy.md`). Habits therefore use only positions measured at the event. Continuous paths are out of scope.
- Casts logged after a round has ended are left out: 113,398 of 1,512,206 (7.5%), in a burst about one second after the end, almost all on signature abilities being reset.
- Ability casts use the caster position from the official supplement. GRID records where an ability was cast from, not where it landed; for traps, cameras and walls the two are a few metres apart.
- Map geometry: GRID positions are in game units. Location names and the standard minimap orientation come from the community callout list (`tools/fetch_callouts.py`, numbers and names only). The floor plan is drawn from where players stood. No game art is used.

## Team changes

A **move** is two consecutive stints of the same `player_id` on different `team_id`s, each with at least 3 series: 233 moves (183 individual, 50 group moves where 3 or more teammates made the same switch in the same month).

**Stayers** are players who did not change teams. Each stint with at least 6 series is split at its longest internal break, leaving at least 3 series on each side, so that the prediction spans an event or season boundary as a move does. Splitting at the middle of the stint left only a few days between the two halves; the longest break gives a median of about 41 days, against about 91 for moves.

## Habits measured

| Id | Habit | Context | Source |
|---|---|---|---|
| H1 | Main role (Duelist, Initiator, Controller, Sentinel) | per player | agent played each round |
| H2 | Agent | per role | agent played each round |
| H3 | Where the player first meets the enemy on defense (first damage dealt or taken) | per map and role | position at the damage event |
| H4 | Where the player places utility during the buy phase on defense | per map and role | caster position from the supplement |
| H5 | Operator held at the end of the buy phase | per role | inventory at the end of the buy phase |

Zones for H3 (6 per map) and H4 (12 per map) are clusters of league-wide positions. Role-specific habits are skipped when the player's main role changed. Each side needs 20 rounds (8 defense rounds per map for zones).

## Metric: information gain over the league

For each habit and each player, the "before" rounds give a prediction for the "after" rounds.

- **League prior**: the distribution of that habit across the league for the player's role (and map), with the player's own rounds removed. This is what a coach knows without scouting the player. It is built from both seasons, matches after the move included, so it knows a little more than a coach would; the backtest below uses only earlier matches.
- **Player prediction**: the player's "before" distribution, smoothed toward the league prior with a number of pseudo-rounds chosen on the tuning set.
- **Gain**: mean log2 ratio of the player prediction to the league prior over the "after" rounds, in bits per round. Zero means scouting the player is no better than knowing the league.
- **Carryover share** = movers' mean gain / stayers' mean gain. 1 means the habit is as useful after a move as without one.

Means come with a bootstrap 95% interval that resamples players, so the moves of one player stay together. The simpler "same most frequent value" rate is reported next to it, with a Wilson interval.

A first version used only that hit rate. It hid that, for H3, the league's most common zone predicts a player's zone better than their own history, even for players who did not move. The gain metric makes that visible: H3 carries almost no personal information.

**Trust label** per habit (`evaluate.badges()`, shown on the player card; the scouting report shows the set-up share): *not a personal habit* when stayers gain under 0.02 bits per round; *holds* when movers' gain is above zero with 95% confidence and the share is at least 0.5; *partly holds* when it is above zero but the share is lower; *re-scout* otherwise.

## Tuning and held-out data

- Smoothing is chosen on moves (and stayer splits) whose "after" side starts in 2025.
- Headline numbers use moves that start in 2026, which are not used for tuning. Individual moves, group moves and gaps of 30 days or more are reported separately.

## Backtest of the scouting report

For every team that took in 2 or more new players in the same month of 2026, and every map where it then played at least 20 rounds on the side tested after its first match there (run once on defense and once on attack, same method; 35 teams on defense, 34 on attack). Everything is scored only on the matches after the roster's first match on the map:

- **Actual**: the team's own set-up spots in the matches after its first match on the map. A shown spot counts as used when the team cast the same ability within 6 m (Viper's wall: within 15 m and 20 degrees of aim) in at least 2 rounds on that side; the team's main spots are its top 4 per agent used in at least 15% of rounds, ties kept. A team is followed to the end of the data, later line-up changes included.
- **The report as a coach sees it before the first match**: the five players' set-ups on every agent they played before that date, on any team, plus the league standards for those agents built from every other player. Nothing uses what the team did afterwards.
- **With the agents of the first match**: the player report and the league report restricted to the agents the roster played in its first match on that map, as the report's switch does, to separate "wrong agent" from "wrong place". The first match itself is not scored.
- **Control**: for each "their own" spot, the same rule applied to every other team on the same map and period that has none of the five players and at least 20 rounds after its own first match (with the first-match agents, only teams that also played that agent in theirs). It is reported with all their rounds and with each team cut to the roster's number of rounds. The 95% interval of the gap resamples teams.
- **Lineups**: the lineups the players' history shows (thrown utility cast within 3 m with aim directions within 20 degrees), with the first-match agents; a lineup counts as used when the team threw the same ability within 3 m and 20 degrees in at least 2 later rounds.

A spot counts as predicted when a report shows the same ability within 6 m. Reported: the share of the team's main spots each report showed, the share of shown spots the team then used, and how often the "their own" spots were used. A spot is "their own" when no shown league standard of the same ability is within 6 m and other players used the ability within 6 m in under 20% of their rounds with that agent, measured on matches before the change date.

## Guards the product shows

- **Thin evidence** (scouting report): agents with fewer than 3 series of history are flagged; every set-up shows its round count and series count.
- **Measured trust** (scouting report): the share of set-up scouting value kept after a team change (measured on defense, so shown on defense pages only) and the backtest figures of the page's side, printed with their counts.
- **Counter ideas** (scouting report): one per opponent set-up, written per ability and side (32 texts), followed by that set-up's numbers and labelled a suggestion.
- **Operator** (scouting report): holders need at least 2 rounds with an Operator; kill positions need 3 kills in 2 or more rounds within 4 m; in roster mode the section says that the held-out evaluation found Operator use set mostly by role and map.
- **Player card** (`python -m carryover.report --player NAME`): each habit before and after a move with its trust label; role-specific habits are marked *not comparable* when the main role changed, and habits the league explains as well as the player's own history are labelled *not a personal habit*.

## Case study

Cloud9 GC's roster from July 2026, most of it from Ghost Gaming. The report is built from matches before 13 July 2026, then checked against what Cloud9 GC played on Lotus from 13 July to 3 September 2026 (UTC). One case; the backtest above is the general evidence.

## Reproduce

```
python -m carryover.cache          # build the cache from the data clone (hours, once)
python tools/validate_cache.py     # rounds per game against official scores
python -m carryover.evaluate       # writes eval/results.md
python -m carryover.backtest       # writes eval/report_backtest.md
```
