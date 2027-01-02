"""Static site for judges and coaches: a coach page that picks an opponent, a side, a map and (for a new roster)
its agents, and opens the matching pre-built report.

Only aggregates leave the cache: each report holds set-up centres, counts, shares and a spread radius, and the
floor plans are smoothed occupancy images. No rounds, casts or positions of single events are written.

Usage:  python -m carryover.site            (writes cache/site/)
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import time
from datetime import date
from pathlib import Path

import pandas as pd

from . import backtest, config, habits, maps, scout, utility

OUT = config.CACHE_DIR / "site"
DATA = config.CACHE_DIR / "site_data"  # computed reports, kept out of the site so a restyle only re-renders
WEB = Path(__file__).resolve().parents[2] / "web"  # files served as they are: the assistant's function
MIN_ROUNDS = 20         # rounds on a map and side before a report is listed
SIDES = {"defender": "defense", "attacker": "attack"}
MIN_FLOOR_CELLS = 8000  # maps with too few positions on record for a whole floor plan (Summit, new in 2026) are left out
LINEUP_KEEP = 4         # a series belongs to the current lineup when it has at least 4 of its 5 latest players
CASE = "roster-52324-2026-02-21-haven-agents"  # opened by default: FlyQuest Red's new roster, the lead example
SELF_TEAMS = {"79": "Cloud9", "3429": "Cloud9 GC"}  # self-scouting: Cloud9's own teams, on their latest lineup


def _slug(*parts: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", "-".join(parts).lower()).strip("-")


def _side_rounds(side: str) -> pd.DataFrame:
    pr = habits.player_rounds()
    pr = pr[(pr.side == side) & (pr.agent != "")]
    return pr.assign(date=pr.series_id.map(utility.series_dates()))


def lineup_start(team_rounds: pd.DataFrame) -> str:
    """First date of the team's current lineup: walk back from the latest series while each series still has
    at least LINEUP_KEEP of the latest series' players."""
    by_series = (team_rounds.groupby("series_id").agg(date=("date", "first"), players=("player_id", set))
                 .sort_values("date", ascending=False))
    latest = by_series.players.iloc[0]
    start = by_series.date.iloc[0]
    for d, players in zip(by_series.date, by_series.players):
        if len(players & latest) < LINEUP_KEEP:
            break
        start = d
    return start


def _drawable(map_name: str, _cache: dict = {}) -> bool:
    if map_name not in _cache:
        _cache[map_name] = maps.known(map_name) and int(maps.floor_mask(map_name).sum()) >= MIN_FLOOR_CELLS
    return _cache[map_name]


def _rounds_by_map(pr: pd.DataFrame) -> pd.Series:
    return pr.drop_duplicates(["series_id", "game_id", "round"]).groupby("map").size()


def catalog() -> list[dict]:
    """Every report the site offers, as plain parameters for scout.team_report / scout.roster_report."""
    out = []
    for side in SIDES:
        out += _catalog_side(side)
    return out


def _catalog_side(side: str) -> list[dict]:
    pr = _side_rounds(side)
    teams = utility.team_names()
    names = utility.player_names()
    tail = "" if side == "defender" else "-attack"  # defense links stay as they were first published
    out = []
    for team_id, g in pr.groupby("team_id"):
        if g.date.max() < "2026":
            continue
        start = lineup_start(g)
        cur = g[g.date >= start]
        last = cur.sort_values(["date", "series_id"]).series_id.iloc[-1]
        lineup = sorted({str(names.get(p, p)) for p in cur[cur.series_id == last].player_id}, key=str.lower)
        for map_name, n in _rounds_by_map(cur).items():
            if n >= MIN_ROUNDS and _drawable(map_name):
                out.append({"kind": "team", "side": side, "slug": _slug("team", str(team_id), map_name) + tail,
                            "team_id": str(team_id),
                            "team": str(teams.get(team_id, team_id)), "map": map_name, "after": start,
                            "rounds": int(n), "latest": g.date.max(), "players": lineup})
    for team_id in SELF_TEAMS:  # also when the team has not played in 2026 (Cloud9's VCT team: 2025 only)
        g = pr[pr.team_id == team_id]
        if not len(g):
            continue
        start = lineup_start(g)
        cur = g[g.date >= start]
        last = cur.sort_values(["date", "series_id"]).series_id.iloc[-1]
        lineup = sorted({str(names.get(p, p)) for p in cur[cur.series_id == last].player_id}, key=str.lower)
        for map_name, n in _rounds_by_map(cur).items():
            if n >= MIN_ROUNDS and _drawable(map_name):
                out.append({"kind": "self", "side": side, "slug": _slug("self", team_id, map_name) + tail,
                            "team_id": team_id, "team": str(teams.get(team_id, SELF_TEAMS[team_id])), "map": map_name,
                            "after": start, "rounds": int(n), "latest": g.date.max(), "players": lineup})
    for c in backtest.cohorts():
        after = pr[(pr.team_id == c["team_id"]) & (pr.date >= c["start"])]
        for map_name, n in _rounds_by_map(after).items():
            if n < MIN_ROUNDS or not _drawable(map_name):
                continue
            on_map = after[after["map"] == map_name]
            first = on_map.sort_values(["date", "series_id"]).series_id.iloc[0]
            agents = sorted(on_map[on_map.series_id == first].agent.unique())
            base = {"kind": "roster", "side": side, "team_id": str(c["team_id"]), "team": str(teams.get(c["team_id"], c["team_id"])),
                    "map": map_name, "before": c["start"], "players": [str(p) for p in c["players"]],
                    "player_names": [str(names.get(p, p)) for p in c["players"]], "first_agents": agents,
                    "rounds_after": int(n)}
            slug = _slug("roster", str(c["team_id"]), c["start"], map_name) + tail
            out.append({**base, "slug": slug, "agents": None})
            out.append({**base, "slug": slug + "-agents", "agents": agents})
    return out


def build_report(e: dict) -> scout.Report:
    if e["kind"] in ("team", "self"):
        return scout.team_report(e["team_id"], e["map"], after=e["after"], side=e["side"], self_scout=e["kind"] == "self",
                                 period="from matches with their current lineup (4 or more of its 5 players)")
    return scout.roster_report(e["players"], e["map"], e["before"], check_team=e["team_id"], agents=e["agents"],
                               side=e["side"])


def _menu(entries: list[dict]) -> dict:
    """What the coach page needs to fill its pickers; nothing else."""
    teams, rosters, selfs = {}, {}, {}
    for e in entries:
        side = SIDES[e["side"]]
        if e["kind"] in ("team", "self"):
            t = (teams if e["kind"] == "team" else selfs).setdefault(e["team_id"], {"name": e["team"], "latest": e["latest"], "players": e["players"], "maps": {}})
            t["maps"].setdefault(e["map"], {})[side] = {"slug": e["slug"], "rounds": e["rounds"], "since": e["after"],
                                                        "own": e.get("own", 0)}
        else:
            key = f'{e["team_id"]}|{e["before"]}'
            r = rosters.setdefault(key, {"team": e["team"], "first": e["before"], "players": e["player_names"],
                                         "maps": {}})
            m = r["maps"].setdefault(e["map"], {}).setdefault(side, {"agents": e["first_agents"],
                                                                     "rounds_after": e["rounds_after"]})
            m["agents_slug" if e["agents"] else "day_one_slug"] = e["slug"]
            m["own_agents" if e["agents"] else "own_day_one"] = e.get("own", 0)
    trust = {}
    for side, word in SIDES.items():
        path = backtest.bt_path(side)
        if path.exists():
            bt = pd.read_parquet(path).sum(numeric_only=True)
            trust[word] = {"agents": f"{bt.added_used / bt.added_n:.0%}", "day_one": f"{bt.x_own_used / bt.x_own_n:.0%}"}
            for key, known in (("agents_others", True), ("day_one_others", False)):
                c = scout.others_use(side, known)
                trust[word][key] = f" (other teams used the same spots {c['others']:.0%} of the time)" if c else ""
    return {"teams": teams, "rosters": rosters, "self": selfs, "case": CASE, "trust": trust}


def _one(e: dict) -> tuple[dict, str | None]:
    """Build one report page (runs in a worker process). The computed report is kept in DATA, so later builds
    only render it again; pass --fresh after a change to the method."""
    import pickle

    path = DATA / f"{e['slug']}.pkl"
    if path.exists():
        rep = pickle.loads(path.read_bytes())
    else:
        try:
            rep = build_report(e)
        except SystemExit as err:  # unknown name or no data: left out of the menu
            print(f"skip {e['slug']}: {err}", flush=True)
            rep = None
        path.write_bytes(pickle.dumps(rep))
    if rep is None or not rep.items:
        return e, None
    e = {**e, "own": sum(it.layer == "own" for it in rep.items)}
    html_page = scout.render(rep, floor_href=f"../floors/{e['map']}.png", embedded=True, method_href="../method.html")
    return e, (html_page, json.dumps(scout.facts(rep), ensure_ascii=False, separators=(",", ":")))


def _kept(e: dict) -> dict:
    import pickle

    path = DATA / f"{e['slug']}.pkl"
    rep = pickle.loads(path.read_bytes()) if path.exists() else None
    return {**e, "own": sum(it.layer == "own" for it in rep.items)} if rep else e


def build(limit: int | None = None, resume: bool = False, workers: int = 1, fresh: bool = False) -> None:
    from concurrent.futures import ProcessPoolExecutor

    if fresh and DATA.exists():
        shutil.rmtree(DATA)
    DATA.mkdir(parents=True, exist_ok=True)
    entries = catalog()
    if limit:
        keep = {CASE, CASE.removesuffix("-agents")}
        entries = [e for e in entries if e["slug"] in keep] + [e for e in entries if e["slug"] not in keep][:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    if not resume:
        for old in OUT.iterdir():  # clear the contents, keep the folder (a local preview server may sit in it)
            if old.name != ".vercel":  # keep the link to the hosting project
                shutil.rmtree(old) if old.is_dir() else old.unlink()
    (OUT / "r").mkdir(exist_ok=True)
    (OUT / "floors").mkdir(exist_ok=True)
    for m in sorted({e["map"] for e in entries}):
        png, _ = maps.floor_png(m, scout.FLOOR, scout.FLOOR_EDGE)
        (OUT / "floors" / f"{m}.png").write_bytes(png)
    done, todo, t0 = [], [], time.time()
    for e in entries:
        (done if resume and (OUT / "r" / f"{e['slug']}.html").exists() else todo).append(e)
    done = [_kept(e) for e in done]  # a kept page still needs its count of set-ups of their own for the menu
    print(f"{len(done)} reports kept, {len(todo)} to build with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (e, page) in enumerate(pool.map(_one, todo, chunksize=4), 1):
            if page:
                page_html, page_facts = page
                (OUT / "r" / f"{e['slug']}.html").write_text(page_html, encoding="utf-8")
                (OUT / "r" / f"{e['slug']}.json").write_text(page_facts, encoding="utf-8")
                done.append(e)
            if i % 25 == 0:
                print(f"{i}/{len(todo)} built, {time.time() - t0:.0f} s", flush=True)
    order = {e["slug"]: k for k, e in enumerate(entries)}
    done.sort(key=lambda e: order[e["slug"]])
    menu = _menu(done)
    (OUT / "index.html").write_text(index_page(menu), encoding="utf-8")
    (OUT / "method.html").write_text(method_page(), encoding="utf-8")
    (OUT / "judges.html").write_text(judges_page(), encoding="utf-8")
    (OUT / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
    (OUT / "api").mkdir(exist_ok=True)  # the assistant's serverless function; its keys live in the host's settings
    shutil.copyfile(WEB / "api" / "ask.js", OUT / "api" / "ask.js")
    (OUT / "vercel.json").write_text(json.dumps({
        "headers": [{"source": "/(.*)", "headers": [{"key": "X-Robots-Tag", "value": "noindex, nofollow"}]}],
        "functions": {"api/ask.js": {"maxDuration": 60}},
    }, indent=2), encoding="utf-8")
    print(f"{len(done)} reports in {OUT} ({time.time() - t0:.0f} s)")


def index_page(menu: dict) -> str:
    built = date.today().strftime("%d %b %Y").lstrip("0")
    return (INDEX.replace("__MENU__", json.dumps(menu, separators=(",", ":"))).replace("__BUILT__", html.escape(built))
            .replace("__FONTS__", scout.FONTS).replace("__THEMEHEAD__", scout.THEME_HEAD)
            .replace("__THEMETOGGLE__", scout.THEME_TOGGLE).replace("__THEMEJS__", scout.THEME_JS))



DOC_CSS = """
.doc { max-width:860px; } .doc h2 { margin-top:40px; } .doc p, .doc li, .doc dd { color:var(--ink-2); }
.doc ul, .doc ol { padding-left:22px; } .doc li { margin:8px 0; } .doc a { color:var(--ink); }
.back { display:inline-flex; align-items:center; min-height:44px; font-weight:500; color:var(--ink); }
.doc dl { display:grid; grid-template-columns:max-content 1fr; gap:8px 18px; margin:12px 0; }
.doc dt { font-weight:600; color:var(--ink); } .doc dd { margin:0; }
.doc table { border-collapse:collapse; width:100%; margin:12px 0; font-size:15px; }
.doc th, .doc td { text-align:left; vertical-align:top; padding:9px 10px; border-bottom:1px solid var(--line); }
.doc th { color:var(--ink); font-weight:600; } .doc td { color:var(--ink-2); }
.where td ul { margin:6px 0 0; padding-left:18px; } .where td li { margin:4px 0; } .where td:first-child { color:var(--ink); font-weight:600; }
.try { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; margin:14px 0; padding:0; list-style:none; }
.try li { margin:0; border:1px solid var(--line); border-radius:8px; padding:14px 16px; }
.try a { display:block; font-weight:600; margin-bottom:4px; }
.doc .try { padding-left:0; } .jump { display:flex; flex-wrap:wrap; gap:6px 22px; }
@media (max-width: 820px) { .top .brand span { display:none; } }
@media (max-width: 640px) { .doc dl { grid-template-columns:1fr; } .doc dt { margin-top:8px; }
  .where, .where tbody, .where tr, .where td { display:block; } .where tr:first-child { display:none; }
  .where tr { padding:14px 0; border-bottom:1px solid var(--line); } .doc .where td { padding:0; border:0; }
  .where td:first-child { font-size:17px; margin-bottom:4px; } .where td li { margin:8px 0; } }
"""


def _doc(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>{title} · Carryover</title>{scout.THEME_HEAD}{scout.FONTS}<style>{scout.CSS}{DOC_CSS}</style></head>
<body>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>{scout.THEME_TOGGLE}</header>
<main class="doc">
<a class="back" href="./">&larr; Back to the coach page</a>
{body}
</main>
<script>{scout.THEME_JS}</script>
</body></html>"""


def judges_page() -> str:
    """A guided tour for judges: what to try, what each part of a report means, and where the evidence is."""
    return _doc("For judges", """
<h1>For judges: Carryover in five minutes</h1>
<p class="subtitle">In VALORANT, defenders hide gadgets, such as a small alarm robot, and the team that knows where they are can avoid
them. When a team changes its players, its old matches no longer show what it will do. Carryover looks at what each player did on
their old teams, draws it on the map, and lets the coach ask questions about it. Nothing to install.</p>
<p class="jump"><a href="https://youtu.be/aIa3e5BOgQk"><b>Watch the video</b></a> <a href="./"><b>Open the live site</b></a>
<a href="#try"><b>Six things to try</b></a></p>

<h2>Where each judging criterion is answered</h2>
<p>Each link opens the evidence itself.</p>
<table class="where">
  <tr><th>Criterion</th><th>Where to look</th></tr>
  <tr><td>Technological implementation</td><td>A pipeline from the official GRID feeds to 1,261 reports, built in PyCharm with Junie.
  <ul>
    <li><a href="https://github.com/BriceZemba/carryover#how-it-works">How it works</a>: the pipeline diagram and the numbers behind it, and <a href="https://github.com/BriceZemba/carryover/tree/main/src/carryover">the code</a></li>
    <li><a href="https://github.com/BriceZemba/carryover#jetbrains-tools">What PyCharm and Junie did</a>, and the <a href="https://github.com/BriceZemba/carryover/tree/main/.idea/runConfigurations">ten shared run configurations</a></li>
    <li>299 tests, 259 written by Junie: <a href="https://github.com/BriceZemba/carryover/tree/main/tests">Python</a>, <a href="https://github.com/BriceZemba/carryover/tree/main/web/tests">JavaScript</a>, and
    <a href="https://github.com/BriceZemba/carryover/actions/workflows/tests.yml">their runs on every push</a>, with the no-data check</li>
    <li><a href="https://github.com/BriceZemba/carryover/blob/main/AI_SHOWCASE.md">The story of 27 Junie tasks</a>, and the <a href="https://github.com/BriceZemba/carryover/blob/main/AI_WORKLOG.md">AI work log</a>: which tool did each step</li>
  </ul></td></tr>
  <tr><td>Design</td><td>This site: one flow from the opponent to a printable brief.
  <ul>
    <li><a href="./#team-3429-lotus">A report on the coach page</a>: try the filters, the full-screen map, the light and dark themes and <b>Print or save PDF</b>; it also works on a phone</li>
    <li><a href="./#roster-52324-2026-02-21-haven-agents">The AI assistant</a> beside each report (access code in the submission)</li>
    <li><a href="https://github.com/BriceZemba/carryover#what-a-coach-gets">What a coach gets</a>, feature by feature</li>
  </ul></td></tr>
  <tr><td>Potential impact</td><td>Most 2027 rosters changed players: of the eight VCT Americas partner teams, only one kept its 2026 five.
  <ul>
    <li><a href="https://github.com/BriceZemba/carryover#why-it-matters">Why it matters</a>, and for whom</li>
    <li><a href="r/roster-52324-2026-02-21-haven-agents.html">A new roster, read before its first match</a>, then
    <a href="r/team-52324-haven.html">what it really played</a></li>
    <li><a href="https://github.com/BriceZemba/carryover#what-we-measured">What we measured</a> on 35 reshuffled teams, and <a href="method.html">how the numbers are made</a></li>
    <li><a href="https://github.com/BriceZemba/carryover#three-people-tried-it">Three people tried it</a>, a head coach among them: times, scores and criticism</li>
  </ul></td></tr>
  <tr><td>Quality of the idea</td><td>Scout the players, not the old team, and say how far to trust each line.
  <ul>
    <li><a href="https://github.com/BriceZemba/carryover#how-it-differs">How it differs</a> from about 240 public repositories of this hackathon</li>
    <li><a href="r/roster-52324-2026-02-21-haven-agents.html#:~:text=How%20far%20to%20trust%20it">How far to trust it</a>: figures measured on real roster changes</li>
    <li><a href="method.html#:~:text=Set-ups%2C%20the%20league%20reference">League standards or their own</a>: how the two are told apart</li>
    <li><a href="r/team-3429-lotus-attack.html#sitecalls">Which site follows each signal</a> and <a href="r/team-53005-split.html#operator">the Operator's timing and angles</a></li>
  </ul></td></tr>
  <tr><td>Presentation</td><td>The problem, the product working and the results, in under three minutes.
  <ul>
    <li><a href="https://youtu.be/aIa3e5BOgQk">Demo video</a> (2 min 25)</li>
    <li><a href="https://github.com/BriceZemba/carryover#readme">The repository's README</a> and the <a href="https://devpost.com/software/carryover-k2yl3v">Devpost page</a></li>
  </ul></td></tr>
</table>

<h2 id="try">Six things to try</h2>
<ol class="try">
  <li><a href="./#roster-52324-2026-02-21-haven-agents">1. A new roster: FlyQuest Red, Haven, defense</a>Built only from
  the players' matches on their previous teams before 21 February 2026, with the agents of the roster's first match. Look
  for Killjoy's Alarmbot at B Site, tagged <b>Their own</b>, then scroll to <b>Checked against what FlyQuest Red then
  did</b> and <b>How far to trust it</b>.</li>
  <li><a href="./#team-52324-haven">2. The same team, months later: FlyQuest Red, Haven, defense</a>What they really played.
  The Alarmbot is back at B Site: open <b>Rounds to check on VOD</b> under it and find 20 July 2026, against Cloud9 GC.</li>
  <li><a href="./#team-3429-lotus-attack">3. Which site follows: Cloud9 GC, Lotus, attack</a>Scroll to <b>What follows:
  signals and the site</b>: with four or more attackers at C twenty seconds in, C was planted in 12 of 14 rounds. The bar counts every
  round, the ones without a plant too, and the row says what to expect in a new match.</li>
  <li><a href="./#team-53005-split">4. The Operator: Team Liquid Visa, Split, defense</a>Scroll to <b>Operator on
  defense</b>: the sentence under the title says who holds it and when the kills come (first 20 s, 20 to 40 s, after
  40 s); below are opening kills and the angles drawn as arrows between named locations.</li>
  <li><a href="./#self-3429-haven">5. Scout Cloud9 itself: Cloud9 GC, Haven, defense</a>The same report on our own
  matches, read as an opponent's analyst would. The higher a share, the more predictable we are; each set-up lists what an
  opponent may try, and <b>Rounds to check on VOD</b> gives the matches and round numbers to review.</li>
  <li><a href="./#roster-52324-2026-02-21-haven-agents">6. The AI assistant, on the first report</a>Press <b>AI assistant</b>, enter
  the access code given in the submission, and ask <i>Where will they put the Alarmbot, and what should we do?</i> Click a number
  beside a claim to open the row that proves it. Then try <b>Game plan</b>, and <b>Player brief</b> in another language.</li>
</ol>

<h2>How to use the coach page</h2>
<ol>
  <li><b>Choose the opponent.</b> <i>Established team</i> reads a team from its current lineup's matches. <i>New roster</i>
  reads a team that changed two or more players from each player's history on their previous teams. You can also search a
  team or a player by name in the top bar (press <kbd>/</kbd>). <i>Scout Cloud9</i> runs the same report on Cloud9's own
  matches.</li>
  <li><b>Choose the side and the map.</b> The red number on a map button is how many set-ups of their own the opponent has
  there: start with the highest.</li>
  <li><b>For a new roster</b>, the switch <i>Only the agents of their first match</i> narrows the report to those agents; the
  trust figures change with it.</li>
  <li><b>Narrow it down</b> with the filters above the map: player, agent, ability, the team's composition and the game
  patch. With a composition or patch chosen, each share is recounted over those rounds only (marked with *).</li>
  <li><b>Open Rounds to check on VOD</b> under a set-up: the latest games with it, and the round numbers, to confirm it
  on footage before the meeting.</li>
  <li><b>Ask the AI assistant</b> instead of reading everything. It has three tabs: <b>Ask</b> (chat), <b>Game plan</b> (staff), and
  <b>Player brief</b> (translated for players). It uses only the report on screen, cites its rows, and an answer holding a figure
  that is not in the report is refused.</li>
  <li><b>Copy link</b> shares this report; <b>Print or save PDF</b> gives a printable version, main points on page one.</li>
</ol>

<h2>How to read a report</h2>
<dl>
  <dt>The headline</dt><dd>The set-up to prepare for first, with its numbers: how many rounds out of the rounds played with
  that agent, and when it is set.</dd>
  <dt>Coloured marker</dt><dd>One of the opponent's set-ups: casts of one ability within 3 m of each other. The ring around
  it is its spread. Colour is the utility family (trap or alarm, camera or device, wall or slow).</dd>
  <dt>Grey dashed ring</dt><dd>A league standard for the same agents that this opponent does not use.</dd>
  <dt>Their own</dt><dd>Other teams set this ability within 6 m of the spot in under 20% of their rounds with that agent (the
  row shows the rate): general preparation would miss it.</dd>
  <dt>Standard</dt><dd>The opponent uses it, and so does the rest of the league.</dd>
  <dt>89% 34/38</dt><dd>Set in 34 of the 38 rounds played on that side with that agent.</dd>
  <dt>Buy phase, 0-20 s</dt><dd>When it is usually set, and the share of casts in that window.</dd>
  <dt>Counter idea</dt><dd>A suggestion written for that ability and side, filled in with the set-up's place, timing and count.
  Not a tested play, and the page says so.</dd>
  <dt>Kills by time</dt><dd>For an Operator holder or angle: the share of kills in the first 20 s after the buy phase,
  between 20 and 40 s, and after 40 s.</dd>
  <dt>Operator angle</dt><dd>The shooter's named location to the victims', with kills, opening kills (first kill of the round)
  and the median time.</dd>
  <dt>Thin evidence</dt><dd>An agent with fewer than 3 series of history: read with care.</dd>
</dl>

<h2>What the numbers rest on</h2>
<ul>
  <li>857 series of official GRID data (VCT Americas 2025, Masters Toronto 2025, Game Changers 2025-2026); rounds per game
  match the official scores in 2,080 of 2,081 games.</li>
  <li>A backtest on teams reshuffled in 2026, 35 on defense and 34 on attack: with the agents of the roster's first match on the map, 78% of the players'
  "their own" set-ups were used again in its later matches on defense (38 of 49). Before any match, 38% (48 of 128),
  because players often switch agents after a move.</li>
  <li>The control: the league's other teams used those same spots 45% and 18% of the time. On defense the players' history
  adds 33 and 19 points; on attack no clear edge over other teams was measured, and the attack reports say so.</li>
  <li>Site calls chosen on a team's earlier matches and counted on its later ones: the called site followed in 57% of the
  rounds with a position signal (2,063 of 3,598) and 53% with a utility signal (1,530 of 2,895), against 34% for that site in all their rounds.</li>
  <li>The full method: <a href="method.html">How the tactical numbers are made</a>.</li>
</ul>

<h2>Limits</h2>
<ul>
  <li>The data shows where an ability was cast from, not where it landed.</li>
  <li>Counter ideas are suggestions, not tested plays.</li>
  <li>The data ends on 3 September 2026, before the Corrode rework of patch 13.08.</li>
</ul>
""")


def method_page() -> str:
    """How the tactical numbers are made: the method page linked from the coach page and every report."""
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in scout.method_notes())
    site_call_notes = "".join(f"<li><b>{html.escape(value)}</b> {html.escape(title)}: {html.escape(text)}</li>"
                              for value, title, text in scout.site_call_trust())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>How the tactical numbers are made · Carryover</title>{scout.THEME_HEAD}{scout.FONTS}<style>{scout.CSS}
.doc {{ max-width:820px; }} .doc h2 {{ margin-top:40px; }} .doc p, .doc li {{ color:var(--ink-2); }}
.doc ul {{ padding-left:20px; }} .doc li {{ margin:8px 0; }} .doc a {{ color:var(--ink); }}
.back {{ display:inline-flex; align-items:center; min-height:44px; font-weight:500; color:var(--ink); }}
</style></head>
<body>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>{scout.THEME_TOGGLE}</header>
<main class="doc">
<a class="back" href="./">&larr; Back to the coach page</a>
<h1>How the tactical numbers are made</h1>
<p class="subtitle">The same method builds every report on this site. Each report lists the matches it rests on under
"Data behind this page", and its own trust figures under "How far to trust it".</p>
<h2>Data</h2>
<p>Official GRID esports data provided for the Cloud9 x JetBrains hackathon: VCT Americas 2025, Masters Toronto 2025 and
Game Changers 2025-2026. An established team is read from the matches of its current lineup (4 or more of its 5 players);
a new roster from each player's matches on their previous teams, before the date the roster first played.</p>
<h2>Other sources</h2>
<ul>
  <li>Map location names and the standard minimap orientation: the community API at valorant-api.com (<code>/v1/maps</code>),
  names and numbers only; no images are used.</li>
  <li>The figures on 2027 roster changes quoted on the For judges page and in the submission: TalkEsport, "Every VCT 2027 Roster
  So Far", updated 5 December 2026.</li>
  <li>The counter ideas were checked against public descriptions of each ability and its patch notes.</li>
</ul>
<h2>Set-ups, the league reference and the Operator</h2>
<ul>{notes}</ul>
<h2>Trust figures</h2>
<p>Two measurements, both on the team changes of 2026. A held-out evaluation of those changes measures how much of a player's habit survives a move, against players who stayed. A backtest on the
rosters reshuffled in 2026 rebuilds each roster's report from the players' history before its first match, then checks it
against what the new team ran after its first match on each map, on each side. The same spots are then looked up in every
other team's matches, to see what the figure would be without knowing these players. The figures shown on a report are the ones that apply to it.</p>
<p>Site calls on attack reports are checked a third way: for each team and map with 4 or more series, the series are
sorted by date, calls are chosen on the first half with the report's rule and counted on the second half.</p>
<ul>{site_call_notes}</ul>
<h2>What is shown, and what is not</h2>
<p>Only aggregates: each set-up is one centre with its spread, and a thrown placeable may add its consistent aim as an
  arrow from the cast spot, never a landing point. Repeated throws show the same cast-spot-and-direction view; formations,
  plant zones and outcomes are counted by rounds. Position samples and action times are measured from the end of the buy
  phase. No individual casts or player positions are drawn. This demo is removed after the judging period.</p>
<p>Carryover is an independent hackathon project, not owned or endorsed by Cloud9 or JetBrains. It isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
involved in producing or managing Riot Games properties. Riot Games, VALORANT and all associated properties are trademarks
or registered trademarks of Riot Games, Inc. Floor plans are drawn from player positions; no game art is used.</p>
</main>
<script>{scout.THEME_JS}</script>
</body></html>"""


INDEX = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Carryover · VALORANT utility scouting</title>
__THEMEHEAD__
__FONTS__
<style>
:root { color-scheme:light dark; --own:light-dark(#c4170d,#ff7b6f);
  --bg:light-dark(#ffffff,#16191c); --steel:light-dark(#d5dbe0,#1f2428); --steel-2:light-dark(#e9edf0,#252a2f);
  --line:light-dark(#c4cbd2,#323940); --ink:light-dark(#0b0d0f,#f1f3f5); --ink-2:light-dark(#39414a,#b9c1c9);
  --ink-3:light-dark(#5b646d,#8f99a3); --alarm:#e8251a;
  --head:"Inter Tight","Inter","Segoe UI",system-ui,sans-serif; --body:"Inter","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; min-width:0; }
:root[data-theme="light"] { color-scheme:light; } :root[data-theme="dark"] { color-scheme:dark; }
html, body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 var(--body); -webkit-font-smoothing:antialiased; }
body { overflow-x:clip; }
button, select, input { font:inherit; color:inherit; }
:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
.top { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:14px max(5vw,16px); background:var(--steel); }
.brand { font:700 19px/1 var(--head); letter-spacing:-.01em; }
.brand span { font:500 15px var(--body); color:var(--ink-2); margin-left:10px; }
.top a { color:var(--ink); font-size:15px; font-weight:500; white-space:nowrap; }
.tools { display:flex; align-items:center; gap:14px; flex-wrap:wrap; justify-content:flex-end; }
.top { flex-wrap:wrap; }
@media (max-width: 820px) { .brand span { display:none; } .search { order:3; flex:1 1 100%; max-width:none; }
  .tools a { display:none; } }
.theme { display:flex; flex:none; background:var(--bg); border:1px solid var(--line); border-radius:7px; padding:2px; gap:2px; }
.theme button { min-height:38px; padding:0 12px; border:0; border-radius:5px; background:transparent; cursor:pointer;
  font-weight:500; font-size:14px; color:var(--ink-2); }
.theme button:hover { background:var(--steel-2); color:var(--ink); }
.theme button[aria-pressed="true"] { background:var(--ink); color:var(--bg); }
.search { position:relative; flex:1 1 230px; max-width:300px; }
.search input { width:100%; min-height:44px; border:1px solid var(--line); border-radius:7px; background:var(--bg);
  padding:0 44px 0 12px; font-size:16px; }
.search input::placeholder { color:var(--ink-3); }
.search kbd { position:absolute; right:10px; top:50%; transform:translateY(-50%); font:500 13px var(--body); color:var(--ink-3);
  border:1px solid var(--line); border-radius:4px; padding:1px 7px; pointer-events:none; }
.search input:focus ~ kbd, .search input:not(:placeholder-shown) ~ kbd { display:none; }
.results { position:absolute; z-index:5; left:0; right:0; top:calc(100% + 6px); margin:0; padding:4px; list-style:none;
  background:var(--bg); border:1px solid var(--line); border-radius:8px; box-shadow:0 10px 30px rgba(0,0,0,.18);
  max-height:min(420px,60vh); overflow:auto; }
.results[hidden] { display:none; }
.results li { display:flex; justify-content:space-between; gap:12px; align-items:baseline; padding:10px 12px; border-radius:6px;
  cursor:pointer; }
.results li[aria-selected="true"], .results li:hover { background:var(--steel-2); }
.results b { font-weight:600; } .results span { color:var(--ink-3); font-size:14px; text-align:right; }
.results .none { cursor:default; color:var(--ink-3); } .results .none:hover { background:none; }
.wrap { max-width:1240px; margin:0 auto; padding-left:max(5vw,16px); padding-right:max(5vw,16px); }
.intro { padding-top:clamp(28px,4vw,52px); }
h1 { font:600 clamp(32px,4.6vw,52px)/1.05 var(--head); letter-spacing:-.025em; margin:0; max-width:18em; }
.intro h1 { font-size:clamp(32px,3.1vw,42px); max-width:26em; }
.hero { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:28px 44px; align-items:center; margin:0 0 26px; }
.hero .lede { font-size:19px; margin:16px 0 22px; }
.cta { display:flex; flex-wrap:wrap; gap:10px; }
.cta .go { min-height:48px; padding:0 20px; border:0; border-radius:7px; background:#c4170d; color:#fff; font-weight:600; cursor:pointer; }
.cta .go:hover { background:#a8130b; } .cta .copy { min-height:48px; display:inline-flex; align-items:center; color:var(--ink); text-decoration:none; }
.cta .copy[hidden] { display:none; } .cta .copy:hover { background:var(--steel-2); }
.proof { margin:0; border:1px solid var(--line); border-radius:10px; overflow:hidden; background:var(--steel); }
.proof svg { display:block; width:100%; background:#101316; }
.proof .pl { font:600 4.500px var(--body); fill:#b9c1c9; } .proof .pb { font:600 6px var(--body); fill:#fff; paint-order:stroke; stroke:#101316; stroke-width:1.600px; }
.pulse { fill:none; stroke:#ff5c50; stroke-width:1.200; transform-box:fill-box; transform-origin:center; animation:pulse 2s ease-out infinite; }
@keyframes pulse { from { transform:scale(.9); opacity:1; } to { transform:scale(1.9); opacity:0; } }
@media (prefers-reduced-motion:reduce) { .pulse { animation:none; } }
.proof figcaption { padding:14px 18px 16px; } .proof p { margin:0; } .ptitle { font-weight:600; }
.prow { display:grid; grid-template-columns:172px minmax(0,1fr) auto; gap:12px; align-items:center; margin-top:8px; font-size:15px; color:var(--ink-2); }
.prow i { height:10px; border-radius:5px; background:var(--bg); overflow:hidden; } .prow i b { display:block; height:100%; background:var(--ink-3); }
.prow strong { color:var(--ink); font-variant-numeric:tabular-nums; } .prow.hot i b { background:var(--alarm); }
.proof .pnote { margin-top:12px; font-size:14px; color:var(--ink-2); }
@media (max-width:900px) { .hero { grid-template-columns:minmax(0,1fr); } .hero .lede { font-size:17px; margin:12px 0 16px; } .intro .hero h1 { font-size:28px; } }
@media (max-width:480px) { .prow { grid-template-columns:minmax(0,1fr) auto; } .prow i { grid-column:1 / -1; grid-row:2; }
  .cta .copy, .cta .go { flex:1 1 auto; justify-content:center; padding:0 12px; } }
.lede { color:var(--ink-2); font-size:17px; margin:14px 0 26px; max-width:68ch; }
.howto { margin:0 0 22px; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }
.howto summary { padding:10px 0; color:var(--ink-2); font-weight:600; cursor:pointer; }
.steps { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:0; margin:0 0 22px; padding:0;
  counter-reset:step; }
.steps li { padding:14px 20px 14px 0; counter-increment:step; display:grid; grid-template-columns:30px minmax(0,1fr); gap:0 10px; align-content:start; }
.steps li + li { padding-left:20px; border-left:1px solid var(--line); }
.steps li::before { content:counter(step); width:26px; height:26px; border-radius:50%; background:var(--ink); color:var(--bg);
  display:flex; align-items:center; justify-content:center; font:700 13px var(--head); grid-row:span 2; }
.steps b { font:600 16px/1.3 var(--head); } .steps span { color:var(--ink-2); font-size:15px; }
.steps .own { color:var(--own); font-weight:600; }
@media (max-width:820px) { .steps { grid-template-columns:minmax(0,1fr); } .steps li + li { padding-left:0; border-left:0;
  border-top:1px solid var(--line); } }
.picker { display:flex; flex-wrap:wrap; gap:18px 26px; align-items:flex-end; background:var(--steel); border-radius:8px; padding:18px 20px; }
.group { display:flex; flex-direction:column; gap:8px; }
.group > label, .group > span { font-size:14px; font-weight:500; color:var(--ink-2); }
.grow { flex:1 1 280px; }
.seg { display:flex; background:var(--bg); border:1px solid var(--line); border-radius:7px; padding:3px; gap:3px; }
.seg button { min-height:40px; padding:0 14px; border:0; border-radius:5px; background:transparent; cursor:pointer; font-weight:500;
  white-space:nowrap; }
.seg button:hover:not(:disabled):not([aria-pressed="true"]) { background:var(--steel-2); }
.seg button[aria-pressed="true"] { background:var(--ink); color:var(--bg); }
.seg button:disabled { opacity:.35; cursor:default; }
@media (max-width:480px) { .seg button { flex:1 1 auto; padding:4px 6px; font-size:14px; line-height:1.2; white-space:normal; } }
select { width:100%; min-height:48px; font-size:16px; color:var(--ink); background:var(--bg); border:1px solid var(--line);
  border-radius:7px; padding:0 12px; }
@media (max-width:480px) { select { padding:0 4px; letter-spacing:-.01em; } }
@media screen { h1, p, li, small, .below { text-wrap:pretty; } }
.maps { display:flex; flex-wrap:wrap; gap:6px; }
.maps button { min-height:46px; padding:0 14px; border:1px solid var(--line); border-radius:7px; background:var(--bg); cursor:pointer;
  font-weight:500; }
.maps button small { color:var(--ink-3); font-weight:400; margin-left:6px; font-size:13px; }
.maps button .own { color:var(--own); font-weight:600; margin-left:6px; font-size:13px; }
.maps button[aria-pressed="true"] .own { color:inherit; }
.group > span .key { color:var(--ink-3); font-weight:400; } .group > span .key b { color:var(--own); font-weight:600; }
.copy { min-height:44px; padding:0 14px; border:1px solid var(--line); border-radius:6px; background:var(--bg); cursor:pointer;
  font-weight:500; white-space:nowrap; }
.maps button[aria-pressed="true"] { background:var(--ink); color:var(--bg); border-color:var(--ink); }
.maps button[aria-pressed="true"] small { color:inherit; opacity:.7; }
.below { display:flex; flex-wrap:wrap; justify-content:space-between; gap:10px 28px; padding:12px 2px 0; }
.hint { color:var(--ink-2); font-size:15px; margin:0; max-width:70ch; }
.agents { display:flex; gap:12px; align-items:flex-start; max-width:560px; }
.agents[hidden] { display:none; }
.switch { position:relative; width:44px; height:26px; flex:none; margin-top:1px; }
.switch input { position:absolute; opacity:0; width:100%; height:100%; margin:0; cursor:pointer; }
.switch span { position:absolute; inset:0; background:var(--steel); border:1px solid var(--line); border-radius:26px; pointer-events:none; }
.switch span::after { content:""; position:absolute; top:3px; left:3px; width:18px; height:18px; border-radius:50%; background:var(--bg);
  box-shadow:0 1px 2px rgba(0,0,0,.25); transition:transform .15s; }
.switch input:checked + span { background:var(--ink); border-color:var(--ink); }
.switch input:checked + span::after { transform:translateX(18px); }
.switch input:focus-visible + span { outline:2px solid var(--ink); outline-offset:2px; }
.agents .t { font-weight:600; } .agents .d { color:var(--ink-2); font-size:15px; }
iframe { display:block; width:100%; border:0; min-height:900px; background:var(--bg); }
.framebox { position:relative; }
.framebox.loading iframe { visibility:hidden; }
.loadnote { position:absolute; top:28px; left:0; right:0; margin:0; color:var(--ink-2); font-weight:500; }
.loadnote[hidden] { display:none; }
.reportbar { position:sticky; top:0; z-index:10; background:var(--bg); border-bottom:1px solid var(--line); }
.reportbar-inner { display:flex; align-items:center; justify-content:space-between; gap:16px; max-width:1240px; margin:0 auto;
  padding:8px max(5vw,16px); }
.report-label { margin:0; color:var(--ink-2); font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.report-actions { display:flex; align-items:center; justify-content:flex-end; gap:8px; flex:none; }
.report-actions .copy { min-height:44px; }
footer { background:var(--steel); margin-top:24px; }
footer .wrap { padding-top:28px; padding-bottom:40px; color:var(--ink-2); font-size:15px; }
footer p { margin:0 0 10px; max-width:95ch; } footer b { color:var(--ink); }
.ask button:focus-visible, .ask textarea:focus-visible { outline:2px solid var(--alarm); outline-offset:2px; }
.ask input:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
.ask { position:fixed; top:0; right:0; bottom:0; z-index:30; width:min(420px,100vw); background:var(--bg); color:var(--ink);
  border-left:1px solid var(--line); box-shadow:-8px 0 28px rgb(0 0 0 / .18); display:flex; flex-direction:column; }
.ask[hidden] { display:none; }
.ask > header { display:flex; justify-content:space-between; align-items:center; padding:16px 18px 6px; }
.ask h2 { margin:0; font:600 20px var(--head); }
.ask .x { min-width:44px; min-height:44px; border:0; background:transparent; font-size:22px; cursor:pointer; }
.ask .body { padding:0 18px 18px; overflow-y:auto; flex:1; }
.ask .ai-panel { flex:1; min-height:0; display:flex; flex-direction:column; }
.ask .ai-panel[hidden] { display:none; }
.ask .tablist { display:flex; gap:4px; padding:8px 14px; border-bottom:1px solid var(--line); }
.ask [role="tab"] { flex:1; min-height:42px; border:1px solid transparent; border-radius:7px; background:transparent;
  color:var(--ink-2); font:600 14px var(--body); cursor:pointer; }
.ask [role="tab"][aria-selected="true"] { border-color:var(--line); background:var(--steel-2); color:var(--ink); }
.ask [role="tab"]:focus-visible { outline:2px solid var(--alarm); outline-offset:2px; }
.ask #asklock { padding:0 18px 8px; }
.ask .docctx { margin:12px 18px 4px; color:var(--ink-3); font-size:14px; }
.ask .docintro { margin:0 18px 8px; color:var(--ink-2); font-size:14px; }
.ask .doccontrols { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; padding:4px 18px 12px; }
.ask .doctools { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
.ask .doclang { display:flex; align-items:center; gap:6px; color:var(--ink-2); font-size:14px; }
.ask .doclang select { width:auto; padding:0 8px; }
.ask .doc-paper { flex:1; min-height:0; overflow-y:auto; padding:8px 18px 18px; line-height:1.55; }
.ask .docfoot { color:var(--ink-3); font-size:13px; border-top:1px solid var(--line); padding-top:10px; margin-top:14px; }
.ask .doc-paper h3 { margin:4px 0 14px; font:600 24px/1.2 var(--head); }
.ask .docbody h3 { font:600 15px var(--body); text-transform:uppercase; letter-spacing:.06em; color:var(--alarm); margin:18px 0 6px; }
.ask .docbody ul { margin:0; padding-left:20px; } .ask .docbody li { margin:6px 0; } .ask .docbody p { margin:6px 0; }
.ask .note { color:var(--ink-3); font-size:14px; margin:4px 0 12px; }
.ask .chips { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; } .ask .chips[hidden], .ask [hidden] { display:none; }
.ask .chips button { border:1px solid var(--line); background:var(--steel-2); border-radius:16px; padding:6px 10px; font-size:13px; cursor:pointer; }
.ask input { width:100%; border:1px solid var(--line); border-radius:7px; background:var(--bg); color:var(--ink); padding:10px; font:inherit; }
.ask .codebox { display:flex; gap:8px; margin:8px 0 4px; } .ask .codebox input { flex:1; }
.ask .codebox button { min-height:44px; padding:0 14px; border:1px solid var(--line); border-radius:7px; background:var(--steel-2); color:var(--ink); cursor:pointer; }
.ask .thread { display:flex; flex-direction:column; gap:14px; margin-top:8px; }
.ask .msg { line-height:1.5; white-space:pre-wrap; overflow-wrap:anywhere; }
.ask .msg.user { align-self:flex-end; max-width:85%; background:var(--steel-2); border:1px solid var(--line);
  border-radius:16px 16px 4px 16px; padding:8px 13px; }
.ask .msg.bot { align-self:stretch; }
.ask .msg .cite, .ask .docbody .cite { border:1px solid var(--line); background:var(--steel-2); color:var(--ink); border-radius:5px; padding:0 5px;
  font:600 13px var(--body); cursor:pointer; }
.ask .meta { display:flex; flex-wrap:wrap; align-items:center; gap:4px 10px; color:var(--ink-3); font-size:13px; margin-top:6px;
  white-space:normal; }
.ask .meta button { border:0; background:transparent; color:var(--ink-3); font:inherit; text-decoration:underline; cursor:pointer;
  padding:4px 0; min-height:28px; }
.ask .err { color:var(--own); margin:0; }
.ask .why { color:var(--ink-3); font-size:13px; margin:6px 0 0; padding-left:18px; white-space:normal; }
.ask .ctxline { align-self:center; color:var(--ink-3); font-size:12px; border-top:1px solid var(--line); padding-top:6px;
  width:100%; text-align:center; }
.ask .wait { color:var(--ink-2); display:flex; gap:8px; align-items:center; }
.ask .wait .dots { display:inline-flex; gap:3px; } .ask .wait .dots i { width:6px; height:6px; border-radius:50%; background:var(--ink-3);
  animation:askdot 1s infinite ease-in-out; } .ask .wait .dots i:nth-child(2) { animation-delay:.15s; } .ask .wait .dots i:nth-child(3) { animation-delay:.3s; }
@keyframes askdot { 0%, 80%, 100% { opacity:.25; } 40% { opacity:1; } }
@media (prefers-reduced-motion:reduce) { .ask .wait .dots i { animation:none; opacity:.6; } }
.ask .timer { font-variant-numeric:tabular-nums; color:var(--ink-3); }
.ask .composer { border-top:1px solid var(--line); padding:10px 18px 14px; background:var(--bg); }
.ask .on { color:var(--ink-3); font-size:12px; margin:0 0 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ask .inbox { display:flex; align-items:flex-end; gap:8px; border:1px solid var(--line); border-radius:14px; padding:6px 6px 6px 12px;
  background:var(--steel-2); }
.ask .inbox:focus-within { outline:2px solid var(--alarm); outline-offset:1px; }
.ask .inbox textarea { flex:1; border:0; background:transparent; color:var(--ink); resize:none; font:inherit; line-height:1.45;
  padding:6px 0; max-height:180px; min-height:24px; outline:none; }
.ask .send { flex:none; width:36px; height:36px; border:0; border-radius:50%; background:var(--alarm); color:#fff;
  font:700 18px/1 var(--body); cursor:pointer; }
.ask .send[disabled] { opacity:.45; cursor:default; }
.ask .hint { color:var(--ink-3); font-size:12px; margin:6px 2px 0; }
.ask .tools { display:flex; gap:4px; align-items:center; }
.ask .sz { min-width:40px; min-height:40px; border:1px solid var(--line); border-radius:7px; background:var(--steel-2);
  font:600 18px/1 var(--body); cursor:pointer; color:var(--ink); }
.ask .sz:focus-visible, .askgrip:focus-visible { outline:2px solid var(--alarm); outline-offset:2px; }
.ask .handoff { display:block; margin-top:10px; padding:8px 11px; border:1px solid var(--alarm); border-radius:6px;
  background:transparent; color:var(--ink); font:600 13px var(--body); cursor:pointer; }
.ask .handoff:hover { background:var(--steel-2); }
.ask .handoff:focus-visible { outline:2px solid var(--alarm); outline-offset:2px; }
.askgrip { position:absolute; left:-6px; top:0; bottom:0; width:12px; cursor:ew-resize; touch-action:none; }
.askgrip::after { content:""; position:absolute; left:4px; top:50%; height:48px; margin-top:-24px; width:4px; border-radius:2px;
  background:var(--line); }
.askgrip:hover::after, .askgrip.on::after { background:var(--alarm); }
@media (max-width:700px) { .askgrip, .ask .sz { display:none; } }
.copy[hidden] { display:none; }
@media (max-width:700px) {
  .reportbar-inner { display:grid; grid-template-columns:minmax(0,1fr); gap:6px; padding-top:6px; padding-bottom:6px; }
  .report-actions { width:100%; gap:6px; }
  .report-actions .copy { flex:1 1 auto; min-width:0; padding:0 8px; font-size:14px; }
}
@media print {
  body.docprint > *:not(#ask) { display:none !important; }
  body.docprint #ask { position:static; display:block; width:auto; height:auto; border:0; box-shadow:none; color:#000; background:#fff; }
  body.docprint #ask > :not(.docpanel[data-print="true"]) { display:none !important; }
  body.docprint #ask .docpanel[data-print="true"] { display:flex !important; overflow:visible; }
  body.docprint #ask .docpanel[data-print="true"] .noprint { display:none !important; }
  body.docprint #ask .docpanel[data-print="true"] .docctx { color:#333; margin:0 0 14px; }
  body.docprint #ask .docpanel[data-print="true"] .docfoot { color:var(--ink-3); }
  body.docprint #ask .docpanel[data-print="true"] .doc-paper { display:block !important; overflow:visible; padding:0; }
  body.docprint #ask .docpanel[data-print="true"] .docbody .cite { border:0; background:none; padding:0; font-weight:400; color:#000; }
}
@media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style></head>
<body>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>
<div class="search" role="search">
  <input id="q" type="search" autocomplete="off" spellcheck="false" placeholder="Find a team or a player"
    aria-label="Find a team or a player" role="combobox" aria-expanded="false" aria-controls="results" aria-autocomplete="list">
  <kbd aria-hidden="true">/</kbd><ul class="results" id="results" role="listbox" hidden></ul></div>
<div class="tools">__THEMETOGGLE__<a href="judges.html">For judges</a><a href="method.html">How the tactical numbers are made</a></div></header>
<section class="wrap intro">
  <div class="hero">
    <div>
      <h1>Your opponent changed players? See where they will set up, and who holds the Operator.</h1>
      <p class="lede">Carryover reads what each player did on their old teams, draws it on the map, and says how far to trust it.</p>
      <div class="cta">
        <button type="button" class="go" id="heroopen">Open the example report</button>
        <button type="button" class="copy" id="heroask" hidden>Ask the AI assistant</button>
        <a class="copy" href="judges.html">Tour for judges</a>
      </div>
    </div>
    <figure class="proof">
      <svg viewBox="48 76 152 78" role="img" aria-label="Map of Haven: the spot at B Site where Jazzyk1ns sets Killjoy's Alarmbot">
        <image href="floors/haven.png" x="14" y="19" width="237" height="220"/>
        <text class="pl" x="88" y="137">B Site</text><text class="pl" x="128" y="99">A Sewer</text>
        <circle class="pulse" cx="110" cy="121.5" r="9"/><circle cx="110" cy="121.5" r="8" fill="#e8251a"/>
        <g transform="translate(104.300 115) scale(.19)"><path d="M30 4v9" stroke="#fff" stroke-width="4"/><circle cx="30" cy="5" r="4.500" fill="#fff"/>
          <rect x="9" y="13" width="42" height="29" rx="11" fill="#fff"/><rect x="15" y="20" width="30" height="14" rx="7" fill="#14181c"/>
          <path d="M16 44l-6 10M30 44v10M44 44l6 10" stroke="#fff" stroke-width="5" stroke-linecap="round"/></g>
        <text class="pb" x="122" y="120">Killjoy's Alarmbot,</text><text class="pb" x="122" y="127.500">a hidden alarm robot</text>
      </svg>
      <figcaption>
        <p class="ptitle">A real example: Jazzyk1ns of FlyQuest Red, on Haven</p>
        <div class="prow"><span>Old team, in 2025</span><i><b style="width:32%"></b></i><strong>14 of 44 rounds</strong></div>
        <div class="prow hot"><span>New team, July 2026</span><i><b style="width:92%"></b></i><strong>11 of 12 rounds</strong></div>
        <p class="pnote">The report names this spot from matches played before the new team's first one. Over 35 new line-ups, 78% of such calls on defense came true
          once their agents were known (other teams at the same spots: 45%).</p>
      </figcaption>
    </figure>
  </div>
  <details class="howto">
  <summary>How it works, in three steps</summary>
  <ol class="steps" aria-label="How it works">
    <li><b>Choose the opponent</b><span>A new roster is read from each player's past teams; an established team from its own
      matches. Search by team or player at the top.</span></li>
    <li><b>Read the map</b><span>Coloured markers are their set-ups. <span class="own">Their own</span> means other teams
      rarely do it (under 20% of their rounds, rate on the row): that is what to prepare for. Grey rings are the league's usual set-ups.</span></li>
    <li><b>Prepare the answer</b><span>Each set-up has a counter idea; the Operator part shows who holds it, the angles and
      the timing. Print the brief for the team.</span></li>
  </ol>
  </details>
  <div class="picker">
    <div class="group"><span id="model">Report on</span>
      <div class="seg" id="mode" role="group" aria-labelledby="model">
        <button type="button" data-mode="roster" aria-pressed="true">New roster</button>
        <button type="button" data-mode="team" aria-pressed="false">Established team</button>
        <button type="button" data-mode="self" aria-pressed="false" title="Cloud9's own matches: what opponents can read on us">Scout Cloud9</button>
      </div></div>
    <div class="group grow"><label for="who">Team</label><select id="who"></select></div>
    <div class="group"><span id="sidel">Side</span>
      <div class="seg" id="side" role="group" aria-labelledby="sidel">
        <button type="button" data-side="defense" aria-pressed="true">Defense</button>
        <button type="button" data-side="attack" aria-pressed="false">Attack</button>
      </div></div>
    <div class="group"><span id="mapl">Map <span class="key">· <b>red</b>: set-ups of their own</span></span><div class="maps" id="maps" role="group" aria-labelledby="mapl"></div></div>
  </div>
  <div class="below">
    <p class="hint" id="whohint"></p>
    <div class="agents" id="agentsbox" hidden>
      <label class="switch"><input type="checkbox" id="agents" aria-labelledby="agentst"><span></span></label>
      <div><div class="t" id="agentst"></div><div class="d" id="agentsd"></div></div>
    </div>
  </div>
</section>
<div class="reportarea">
  <div class="reportbar"><div class="reportbar-inner">
    <p class="report-label" id="reportlabel"></p>
    <div class="report-actions">
      <button type="button" class="copy" id="copy">Copy link</button>
      <button type="button" class="copy" id="reportprint">Print or save PDF</button>
      <button type="button" class="copy" id="askbar" aria-controls="ask" aria-expanded="false" hidden>AI assistant</button>
    </div>
  </div></div>
  <div class="wrap"><div class="framebox" id="framebox"><p class="loadnote" id="loadnote" role="status" hidden></p>
    <iframe id="report" title="Scouting report" allow="fullscreen" allowfullscreen></iframe></div></div>
</div>
<aside class="ask" id="ask" hidden aria-label="AI assistant">
  <div class="askgrip" id="askgrip" role="separator" aria-orientation="vertical" aria-label="Drag to resize the panel"
       tabindex="0" title="Drag to make the panel wider or narrower"></div>
  <header><h2>AI assistant</h2><div class="tools">
    <button class="sz" id="asknew" type="button" aria-label="New conversation" title="New conversation">&#8634;</button>
    <button class="sz" id="asknarrow" type="button" aria-label="Narrower panel" title="Narrower">&minus;</button>
    <button class="sz" id="askwide" type="button" aria-label="Wider panel" title="Wider">+</button>
    <button class="x" id="askclose" type="button" aria-label="Close">&times;</button></div></header>
  <div id="asklock">
    <p class="note"><b>Reserved for the judges during the hackathon.</b> Enter the access code given in the submission.</p>
    <div class="codebox"><input id="askcode" type="password" autocomplete="off" aria-label="Access code" placeholder="Access code">
      <button id="asksave" type="button">Use code</button></div>
  </div>
  <div class="tablist" role="tablist" aria-label="AI assistant tools">
    <button type="button" role="tab" id="tab-ask" aria-selected="true" aria-controls="panel-ask" tabindex="0">Ask</button>
    <button type="button" role="tab" id="tab-plan" aria-selected="false" aria-controls="panel-plan" tabindex="-1">Game plan</button>
    <button type="button" role="tab" id="tab-brief" aria-selected="false" aria-controls="panel-brief" tabindex="-1">Player brief</button>
  </div>
  <section class="ai-panel" id="panel-ask" role="tabpanel" aria-labelledby="tab-ask" tabindex="0">
    <div class="body" id="askbody">
      <p class="note">Ask about the report on screen, in any language, and follow up as in a chat. Answers use only this
      report's figures, cite the rows they rest on (click one to see it), and every number is checked against the report.</p>
      <div class="chips" id="askchips">
        <button type="button">What should we prepare for first?</button>
        <button type="button">Who holds the Operator, and when do they get their kills?</button>
        <button type="button">Which of their set-ups are their own?</button>
        <button type="button">Which rounds should our analyst watch on VOD?</button>
        <button type="button">Résume ce rapport en trois points.</button>
        <button type="button">¿Qué debemos preparar contra ellos?</button>
      </div>
      <div class="thread" id="askthread" aria-live="polite"></div>
    </div>
    <div class="composer">
      <p class="on" id="askon"></p>
      <div class="inbox"><textarea id="askq" rows="1" maxlength="400" aria-label="Your question"
        placeholder="Ask about this report…"></textarea>
        <button class="send" id="askgo" type="button" aria-label="Send">&uarr;</button></div>
      <p class="hint">Enter to send · Shift+Enter for a new line</p>
    </div>
  </section>
  <section class="ai-panel docpanel" id="panel-plan" role="tabpanel" aria-labelledby="tab-plan" tabindex="0" hidden data-task="plan">
    <p class="docctx" data-docctx></p>
    <p class="docintro noprint" data-intro="plan">A one-page plan for the staff from this report: what to prepare, who to watch, the rounds to review.</p>
    <div class="doccontrols noprint">
      <label class="doclang"><span>Write it in</span><select class="doclang-select" data-lang>
        <option value="en">English</option><option value="fr">Français</option><option value="es">Español</option>
        <option value="pt">Português</option></select></label>
      <div class="doctools">
        <button type="button" class="copy docwrite" data-write="plan">Write it</button>
        <button type="button" class="copy" data-print="plan" hidden>Print or save PDF</button>
        <button type="button" class="copy" data-copy-doc="plan" hidden>Copy</button>
      </div>
    </div>
    <article class="doc-paper" data-paper="plan" hidden>
      <h3 class="doc-title" data-title="plan"></h3>
      <div class="docbody" data-body="plan" aria-live="polite"></div>
      <p class="docfoot" data-foot="plan"></p>
    </article>
  </section>
  <section class="ai-panel docpanel" id="panel-brief" role="tabpanel" aria-labelledby="tab-brief" tabindex="0" hidden data-task="brief">
    <p class="docctx" data-docctx></p>
    <p class="docintro noprint" data-intro="brief">This report's content for the players, in the language chosen above.</p>
    <div class="doccontrols noprint">
      <label class="doclang"><span>Write it in</span><select class="doclang-select" data-lang>
        <option value="en">English</option><option value="fr">Français</option><option value="es">Español</option>
        <option value="pt">Português</option></select></label>
      <div class="doctools">
        <button type="button" class="copy docwrite" data-write="brief">Write it</button>
        <button type="button" class="copy" data-print="brief" hidden>Print or save PDF</button>
        <button type="button" class="copy" data-copy-doc="brief" hidden>Copy</button>
      </div>
    </div>
    <article class="doc-paper" data-paper="brief" hidden>
      <h3 class="doc-title" data-title="brief"></h3>
      <div class="docbody" data-body="brief" aria-live="polite"></div>
      <p class="docfoot" data-foot="brief"></p>
    </article>
  </section>
</aside>
<footer id="how"><div class="wrap">
  <p>The data, the method and the trust figures are on their own page:
  <a href="method.html">How the tactical numbers are made</a>. Only aggregates are shown; this demo is removed after the judging period.</p>
  <p>Carryover is an independent hackathon project, not owned or endorsed by Cloud9 or JetBrains. It isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
  involved in producing or managing Riot Games properties. Riot Games, VALORANT and all associated properties are trademarks
  or registered trademarks of Riot Games, Inc. Floor plans are drawn from player positions; no game art is used.
  Built __BUILT__.</p>
</div></footer>
<script>
const MENU = __MENU__;
const $ = s => document.querySelector(s);
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const fmt = d => { const [y, m, day] = d.slice(0, 10).split("-"); return `${+day} ${MONTHS[+m - 1]} ${y}`; };
const title = s => s.charAt(0).toUpperCase() + s.slice(1);
const HOWTO_KEY = "carryover-howto", howto = $(".howto");
if (localStorage.getItem(HOWTO_KEY) === "closed") howto.open = false;
howto.addEventListener("toggle", () => {
  if (!howto.open) localStorage.setItem(HOWTO_KEY, "closed");
});
function closeHowto() {
  localStorage.setItem(HOWTO_KEY, "closed");
  howto.open = false;
}
let state = {mode:"roster", who:null, side:"defense", map:null, agents:true};

const teamLike = () => state.mode === "team" || state.mode === "self";
const book = () => state.mode === "self" ? MENU.self : MENU.teams;
function options() {
  if (teamLike())
    return Object.entries(book()).sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(([k, t]) => [k, state.mode === "self" ? `${t.name} (our own matches)` : t.name]);
  return Object.entries(MENU.rosters).sort((a, b) => a[1].team.localeCompare(b[1].team) || a[1].first.localeCompare(b[1].first))
    .map(([k, r]) => [k, `${r.team} · new roster, ${fmt(r.first)}`]);
}
function entry() { return teamLike() ? book()[state.who] : MENU.rosters[state.who]; }
function cell(e, map) { return e && e.maps[map] ? e.maps[map][state.side] : null; }
function slug() {
  const m = cell(entry(), state.map); if (!m) return null;
  if (teamLike()) return m.slug;
  return state.agents ? m.agents_slug : m.day_one_slug;
}
function renderPickers() {
  document.querySelectorAll("#mode button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === state.mode));
  const sel = $("#who");
  sel.innerHTML = options().map(([k, n]) => `<option value="${k}">${n.replace(/</g, "&lt;")}</option>`).join("");
  sel.value = state.who;
  const e = entry();
  $("#whohint").textContent = !e ? "" : state.mode === "self"
    ? `Self-scouting: what an opponent's analyst can read on ${e.name} from its current lineup's matches (latest ${fmt(e.latest)}).`
    : state.mode === "team"
    ? `Latest match on any map: ${fmt(e.latest)}. Each map uses the current lineup's matches only.`
    : `Players: ${e.players.join(", ")}. Report built only from matches before ${fmt(e.first)}.`;
  const sides = new Set(Object.values(e.maps).flatMap(v => Object.keys(v)));
  if (!sides.has(state.side)) state.side = [...sides][0];
  document.querySelectorAll("#side button").forEach(b => {
    b.setAttribute("aria-pressed", b.dataset.side === state.side); b.disabled = !sides.has(b.dataset.side);
  });
  const maps = Object.keys(e.maps).filter(m => cell(e, m)).sort();
  if (!maps.includes(state.map)) state.map = maps[0];
  $("#maps").innerHTML = maps.map(m => {
    const c = cell(e, m), n = teamLike() ? `<small>${c.rounds} rounds</small>` : "";
    const own = teamLike() ? c.own : (state.agents ? c.own_agents : c.own_day_one);
    const o = own ? `<span class="own" title="${own} set-up${own > 1 ? "s" : ""} of their own">${own}</span>` : "";
    return `<button type="button" data-map="${m}" aria-pressed="${m === state.map}">${title(m)}${n}${o}</button>`;
  }).join("");
  const box = $("#agentsbox");
  box.hidden = state.mode !== "roster";
  if (state.mode === "roster") {
    const m = cell(e, state.map), t = MENU.trust[state.side];
    $("#agents").checked = state.agents;
    $("#agentst").textContent = "Only the agents of their first match: " + m.agents.map(title).join(", ");
    $("#agentsd").textContent = !t ? "" : state.agents
      ? `On: only these agents. In the backtest on ${state.side}, ${t.agents} of 'their own' set-ups shown this way were used again${t.agents_others}.`
      : `Off: day-one view, every agent the players had played. On ${state.side}, ${t.day_one} came true${t.day_one_others}: players often switch agents.`;
  }
}
function frameLoading(on) {  // never show the previous opponent's report under the new opponent's name
  $("#framebox").classList.toggle("loading", on);
  $("#loadnote").textContent = on ? "Loading " + reportLabel() + "…" : "";
  $("#loadnote").hidden = !on;
}
function load(write = true) {
  renderPickers();
  if (write) closeHowto();
  const s = slug(); if (!s) return;
  if (typeof resetDocuments === "function") resetDocuments(s);
  const f = $("#report");
  if (!f.src.endsWith("r/" + s + ".html")) { frameLoading(true); f.src = "r/" + s + ".html"; }
  // The address changes only once the coach picks something (or arrived on a link to a report).
  if (write) history.replaceState(null, "", "#" + s);
  const on = document.getElementById("askon"); if (on) on.textContent = "On: " + reportLabel();
  const label = document.getElementById("reportlabel"); if (label) label.textContent = reportLabel();
}
$("#report").addEventListener("load", e => {
  const frame = e.currentTarget, d = frame.contentDocument;
  const s = slug(), path = d ? d.location.pathname : "";
  if (!s || path.endsWith("/r/" + s + ".html") || path.endsWith("/r/" + s)) frameLoading(false);
  if (!d) { frameLoading(false); return; }
  d.documentElement.style.scrollbarWidth = "none";  // the frame is as tall as the report: no scrollbar of its own
  const fit = () => { frame.style.height = d.documentElement.scrollHeight + "px"; };
  fit(); new ResizeObserver(fit).observe(d.body);
  if (window.carryoverTheme) window.carryoverTheme();
});
$("#copy").addEventListener("click", async e => {
  const b = e.currentTarget, url = location.origin + location.pathname + "#" + slug();
  try { await navigator.clipboard.writeText(url); b.textContent = "Link copied"; }
  catch (err) { window.prompt("Copy this link:", url); }
  setTimeout(() => { b.textContent = "Copy link"; }, 2000);
});
$("#reportprint").addEventListener("click", () => {
  const frame = $("#report");
  if (frame.contentWindow) frame.contentWindow.print();
});

// Search: teams by name, players by in-game name, in both modes.
const norm = s => s.normalize("NFD").replace(/[\\u0300-\\u036f]/g, "").toLowerCase();
const INDEX_Q = [];
for (const [k, t] of Object.entries(MENU.teams)) {
  INDEX_Q.push({text: t.name, label: t.name, hint: "Established team", mode: "team", who: k});
  for (const p of t.players || []) INDEX_Q.push({text: p, label: p, hint: `${t.name}, lineup of ${fmt(t.latest)}`, mode: "team", who: k});
}
for (const [k, t] of Object.entries(MENU.self || {}))
  INDEX_Q.push({text: t.name, label: t.name + " (self-scout)", hint: "What opponents can read on us", mode: "self", who: k});
for (const [k, r] of Object.entries(MENU.rosters)) {
  INDEX_Q.push({text: r.team, label: r.team, hint: `New roster, ${fmt(r.first)}`, mode: "roster", who: k});
  for (const p of r.players) INDEX_Q.push({text: p, label: p, hint: `${r.team}, new roster ${fmt(r.first)}`, mode: "roster", who: k});
}
INDEX_Q.forEach(x => x.n = norm(x.text));
let hits = [], active = -1;
const q = $("#q"), list = $("#results");
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
function showResults() {
  const v = norm(q.value.trim());
  if (!v) { list.hidden = true; q.setAttribute("aria-expanded", "false"); return; }
  hits = INDEX_Q.filter(x => x.n.includes(v))
    .sort((a, b) => (b.n.startsWith(v) - a.n.startsWith(v)) || a.text.localeCompare(b.text)).slice(0, 10);
  active = hits.length ? 0 : -1;
  list.innerHTML = hits.length
    ? hits.map((x, i) => `<li role="option" id="hit${i}" data-i="${i}" aria-selected="${i === active}"><b>${esc(x.label)}</b><span>${esc(x.hint)}</span></li>`).join("")
    : '<li class="none" role="option" aria-disabled="true">No team or player with that name in the demo</li>';
  list.hidden = false; q.setAttribute("aria-expanded", "true");
  q.setAttribute("aria-activedescendant", active >= 0 ? "hit0" : "");
}
function mark() {
  list.querySelectorAll("li[data-i]").forEach(li => li.setAttribute("aria-selected", +li.dataset.i === active));
  q.setAttribute("aria-activedescendant", active >= 0 ? "hit" + active : "");
  const li = list.querySelector(`#hit${active}`); if (li) li.scrollIntoView({block: "nearest"});
}
function choose(x) {
  if (!x) return;
  state.mode = x.mode; state.who = x.who;
  q.value = ""; list.hidden = true; q.setAttribute("aria-expanded", "false"); q.blur();
  load(); $(".picker").scrollIntoView({behavior: "smooth", block: "start"});
}
q.addEventListener("input", showResults);
q.addEventListener("keydown", e => {
  if (e.key === "ArrowDown" && hits.length) { active = (active + 1) % hits.length; mark(); e.preventDefault(); }
  else if (e.key === "ArrowUp" && hits.length) { active = (active - 1 + hits.length) % hits.length; mark(); e.preventDefault(); }
  else if (e.key === "Enter") { choose(hits[active]); e.preventDefault(); }
  else if (e.key === "Escape") { q.value = ""; showResults(); }
});
list.addEventListener("mousedown", e => { const li = e.target.closest("li[data-i]"); if (li) { e.preventDefault(); choose(hits[+li.dataset.i]); } });
q.addEventListener("blur", () => setTimeout(() => { list.hidden = true; q.setAttribute("aria-expanded", "false"); }, 100));
document.addEventListener("keydown", e => {
  if (e.key === "/" && !/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName)) { q.focus(); e.preventDefault(); }
});
document.querySelector("#mode").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b || b.dataset.mode === state.mode) return;
  state.mode = b.dataset.mode; state.who = options()[0][0]; load();
});
$("#who").addEventListener("change", e => { state.who = e.target.value; load(); });
$("#side").addEventListener("click", e => { const b = e.target.closest("button"); if (b && !b.disabled) { state.side = b.dataset.side; load(); } });
$("#maps").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { state.map = b.dataset.map; load(); } });
$("#agents").addEventListener("change", e => { state.agents = e.target.checked; load(); });

function fromSlug(s) {
  for (const [mode, src] of [["team", MENU.teams], ["self", MENU.self || {}]])
    for (const [k, t] of Object.entries(src))
      for (const [m, bySide] of Object.entries(t.maps)) for (const [side, v] of Object.entries(bySide))
        if (v.slug === s) return {mode, who:k, side, map:m, agents:true};
  for (const [k, r] of Object.entries(MENU.rosters))
    for (const [m, bySide] of Object.entries(r.maps)) for (const [side, v] of Object.entries(bySide)) {
      if (v.agents_slug === s) return {mode:"roster", who:k, side, map:m, agents:true};
      if (v.day_one_slug === s) return {mode:"roster", who:k, side, map:m, agents:false};
    }
  return null;
}
// ---- Ask the report: a chat on the report on screen ----
const askPanel = $("#ask"), thread = $("#askthread"), askQ = $("#askq"), CODE_KEY = "carryover-code", CHAT_KEY = "carryover-chat";
let chat = JSON.parse(sessionStorage.getItem(CHAT_KEY) || "[]");  // {slug, label, side, map, q, a, model, s, err, why}
let busy = false;
// sideWord:start
function sideWord(text) {
  const words = new Set(String(text).toLowerCase().normalize("NFD").split("")
    .filter(ch => { const code = ch.charCodeAt(0); return code < 768 || code > 879; })
    .join("").match(/[a-z]+/g) || []);
  const attack = ["attack", "attacking", "attacker", "attackers", "offense", "offence", "attaque", "attaquant",
    "attaquants", "ataque", "atacando", "atacante", "atacantes"].some(word => words.has(word));
  const defense = ["defense", "defence", "defending", "defender", "defenders", "defensa", "defendiendo", "defensor",
    "defensores", "defesa", "defendendo"].some(word => words.has(word));
  return attack === defense ? null : attack ? "attack" : "defense";
}
// sideWord:end
function neutralQuestion(text) {
  const words = String(text).toLowerCase().normalize("NFD").split("")
    .filter(ch => { const code = ch.charCodeAt(0); return code < 768 || code > 879; })
    .join("").match(/[a-z]+/g) || [];
  return words.every(word => sideWord(word) === null);
}
function previousNeutralQuestion(turns, index) {
  const turn = turns[index];
  for (let i = index - 1; i >= 0; i--) {
    const earlier = turns[i];
    if (earlier.slug === turn.slug && earlier.side === turn.side && earlier.map === turn.map && neutralQuestion(earlier.q))
      return earlier.q;
  }
  return turn.q;
}
function handoffSide(turn, index, latest, currentSlug, currentMap, currentSide, hasCell) {
  if (index !== latest || turn.pending || (!turn.a && !turn.err) || !turn.side || !turn.map ||
      turn.slug !== currentSlug || turn.map !== currentMap || turn.side !== currentSide) return null;
  const named = sideWord(turn.q);
  if (!named || named === turn.side) return null;
  const other = turn.side === "attack" ? "defense" : "attack";
  return hasCell(other) ? other : null;
}
function sideCell(e, map, side) {
  const current = state.side;
  state.side = side;
  try { return cell(e, map); }
  finally { state.side = current; }
}
function askLock() { $("#asklock").hidden = Boolean(localStorage.getItem(CODE_KEY)); }
const AI_TAB_KEY = "carryover-ai-tab", AI_TABS = ["ask", "plan", "brief"];
let activeAiTab = AI_TABS.includes(sessionStorage.getItem(AI_TAB_KEY)) ? sessionStorage.getItem(AI_TAB_KEY) : "ask";
let focusedAiTab = activeAiTab;
function selectAiTab(name, focus = false) {
  if (!AI_TABS.includes(name)) name = "ask";
  activeAiTab = focusedAiTab = name;
  sessionStorage.setItem(AI_TAB_KEY, name);
  for (const tab of document.querySelectorAll('[role="tab"]')) {
    const selected = tab.id === "tab-" + name;
    tab.setAttribute("aria-selected", String(selected)); tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  $("#asknew").hidden = name !== "ask";
  if (name !== "ask") ensureDocument(name);
  if (focus) $("#tab-" + name).focus();
}
const tablist = $(".tablist");
tablist.addEventListener("click", e => { const tab = e.target.closest('[role="tab"]'); if (tab) selectAiTab(tab.id.slice(4)); });
tablist.addEventListener("keydown", e => {
  const tab = e.target.closest('[role="tab"]'); if (!tab) return;
  const index = AI_TABS.indexOf(tab.id.slice(4));
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    const step = e.key === "ArrowRight" ? 1 : -1, next = AI_TABS[(index + step + AI_TABS.length) % AI_TABS.length];
    focusedAiTab = next;
    for (const name of AI_TABS) $("#tab-" + name).tabIndex = name === next ? 0 : -1;
    $("#tab-" + next).focus(); e.preventDefault();
  } else if (e.key === "Enter" || e.key === " ") {
    selectAiTab(focusedAiTab); e.preventDefault();
  }
});
function reportLabel() {
  const e = entry(); if (!e) return "";
  const who = e.name || (e.team + " (new roster)");
  return who + " · " + title(state.map || "") + " · " + state.side;
}
function askToggle(open) {
  askPanel.hidden = !open;
  $("#askbar").setAttribute("aria-expanded", String(open));
  if (open) {
    selectAiTab(sessionStorage.getItem(AI_TAB_KEY) || activeAiTab);
    askLock(); drawChat(); (localStorage.getItem(CODE_KEY) ? (activeAiTab === "ask" ? askQ : $("#tab-" + activeAiTab)) : $("#askcode")).focus();
  } else $("#askbar").focus();
}
$("#askbar").addEventListener("click", () => askToggle(askPanel.hidden));
// Panel width: drag the left edge, use the - and + buttons, or the arrow keys on the edge; kept for the next visit.
const WIDTH_KEY = "carryover-askw";
function askWidth(w, keep = true) {
  const max = Math.max(320, Math.min(1100, innerWidth - 40));
  w = Math.round(Math.min(max, Math.max(320, w)));
  askPanel.style.width = w + "px";
  if (keep) localStorage.setItem(WIDTH_KEY, String(w));
}
if (localStorage.getItem(WIDTH_KEY) && innerWidth > 700) askWidth(Number(localStorage.getItem(WIDTH_KEY)), false);
const panelWidth = () => askPanel.getBoundingClientRect().width;
$("#asknarrow").addEventListener("click", () => askWidth(panelWidth() - 160));
$("#askwide").addEventListener("click", () => askWidth(panelWidth() + 160));
const grip = $("#askgrip");
grip.addEventListener("pointerdown", e => {
  grip.setPointerCapture(e.pointerId); grip.classList.add("on");
  const move = ev => askWidth(innerWidth - ev.clientX, false);
  const up = () => { grip.classList.remove("on"); askWidth(panelWidth());
    grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); };
  grip.addEventListener("pointermove", move); grip.addEventListener("pointerup", up);
});
grip.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") { askWidth(panelWidth() + 40); e.preventDefault(); }
  if (e.key === "ArrowRight") { askWidth(panelWidth() - 40); e.preventDefault(); }
});
$("#askclose").addEventListener("click", () => askToggle(false));
document.addEventListener("keydown", e => { if (e.key === "Escape" && !askPanel.hidden) askToggle(false); });
$("#asksave").addEventListener("click", () => {
  const c = $("#askcode").value.trim();
  if (c) { localStorage.setItem(CODE_KEY, c); askLock(); (activeAiTab === "ask" ? askQ : $("#tab-" + activeAiTab)).focus(); }
});
$("#askcode").addEventListener("keydown", e => { if (e.key === "Enter") $("#asksave").click(); });
$("#askchips").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { askQ.value = b.textContent; ask(); } });
function grow() { askQ.style.height = "auto"; askQ.style.height = Math.min(askQ.scrollHeight, 180) + "px"; $("#askgo").disabled = busy || !askQ.value.trim(); }
askQ.addEventListener("input", grow);
askQ.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); } });
$("#askgo").addEventListener("click", ask);
$("#asknew").addEventListener("click", () => { chat = []; save(); drawChat(); askQ.focus(); });
function save() { sessionStorage.setItem(CHAT_KEY, JSON.stringify(chat.slice(-30))); }
const escHtml = t => String(t).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const secs = ms => (ms / 1000).toFixed(1) + " s";
function botHtml(t) {
  if (t.err) {
    return '<p class="err">' + escHtml(t.err) + "</p>" + (t.why && t.why.length ? '<ul class="why">' +
      t.why.map(w => "<li>" + escHtml(w) + "</li>").join("") + "</ul>" : "") +
      '<div class="meta"><span>' + secs(t.s) + '</span><button type="button" data-retry="1">Ask again</button></div>';
  }
  return escHtml(t.a).replace(/\\[([A-Za-z]*\\d+|Op)\\]/g, '<button type="button" class="cite" data-tag="$1" data-slug="' +
      escHtml(t.slug) + '">$1</button>') +
    '<div class="meta"><span>' + (t.model === "Gemini" ? "Gemini" : "OpenRouter, free model") + " · " + secs(t.s) +
    ' · numbers checked against the report</span><button type="button" data-copy="1">Copy</button></div>';
}
function drawChat() {
  const out = []; let last = null;
  chat.forEach((t, i) => {
    if (t.slug !== last) out.push('<div class="ctxline">' + escHtml(t.label) + "</div>");
    last = t.slug;
    out.push('<div class="msg user">' + escHtml(t.q) + "</div>");
    const side = handoffSide(t, i, chat.length - 1, slug(), state.map, state.side,
      target => Boolean(sideCell(entry(), t.map, target)));
    out.push('<div class="msg bot" data-i="' + i + '">' + (t.pending ? '<div class="wait"><span class="dots"><i></i><i></i><i></i></span>' +
      'Reading the report <span class="timer" id="asktimer">0.0 s</span></div>' : botHtml(t)) +
      (side ? '<button type="button" class="handoff" data-handoff="' + i + '" data-side="' + side + '">Open the ' + side +
        ' report and ask there</button>' : "") + "</div>");
  });
  thread.innerHTML = out.join("");
  $("#askchips").hidden = chat.length > 0;
  $("#askon").textContent = "On: " + reportLabel();
  const body = $("#askbody"); body.scrollTop = body.scrollHeight;
  grow();
}
thread.addEventListener("click", async e => {
  const c = e.target.closest(".cite"); if (c) { if (c.dataset.slug === slug()) showRow(c.dataset.tag); return; }
  const m = e.target.closest(".msg.bot"); if (!m) return;
  const t = chat[Number(m.dataset.i)];
  const handoff = e.target.closest("[data-handoff]");
  if (handoff) { await openOtherSide(Number(handoff.dataset.handoff), handoff.dataset.side); return; }
  if (e.target.closest("[data-copy]")) {
    try { await navigator.clipboard.writeText(t.a); e.target.textContent = "Copied"; } catch (err) { e.target.textContent = "Select the text to copy"; }
  }
  if (e.target.closest("[data-retry]")) { askQ.value = t.q; chat.splice(Number(m.dataset.i), 1); ask(); }
});
async function openOtherSide(index, target) {
  if (busy) return;
  const turn = chat[index], side = handoffSide(turn, index, chat.length - 1, slug(), state.map, state.side,
    candidate => Boolean(sideCell(entry(), turn.map, candidate)));
  if (!side || side !== target) return;
  const targetCell = sideCell(entry(), turn.map, side);
  const targetSlug = teamLike() ? targetCell.slug : state.agents ? targetCell.agents_slug : targetCell.day_one_slug;
  if (!targetSlug) return;
  const question = previousNeutralQuestion(chat, index), frame = $("#report");
  const context = {mode: state.mode, who: state.who, agents: state.agents};
  const stillOnTarget = () => index === chat.length - 1 && chat[index] === turn && state.mode === context.mode &&
    state.who === context.who && state.agents === context.agents && state.side === side && state.map === turn.map &&
    slug() === targetSlug;
  const targetSrc = "r/" + targetSlug + ".html";
  const path = frame.contentDocument && frame.contentDocument.location.pathname;
  const alreadyLoaded = frame.src.endsWith(targetSrc) && path && path.endsWith("/" + targetSrc);
  const loaded = alreadyLoaded ? Promise.resolve(true) : new Promise(resolve => {
    function onLoad() {
      if (!stillOnTarget()) return resolve(false);
      const path = frame.contentDocument && frame.contentDocument.location.pathname;
      if (path && path.endsWith("/" + targetSrc)) return resolve(true);
      frame.addEventListener("load", onLoad, {once:true});
    }
    frame.addEventListener("load", onLoad, {once:true});
  });
  state.side = side; state.map = turn.map; load();
  if (!await loaded || !stillOnTarget()) return;
  askQ.value = question; ask();
}
// showRow:start
function showRow(tag) {  // a citation scrolls the report to that row and flashes it
  const d = $("#report").contentDocument; if (!d) return;
  const same = '[data-tag="' + tag + '"]';  // a marker on the map carries the tag too: the row comes first
  let el = [...d.querySelectorAll(same)].find(x => !x.ownerSVGElement) || d.querySelector(same);
  if (!el && /^\\d+$/.test(tag)) el = d.querySelector('.list .row[data-n="' + tag + '"]');
  else if (!el && /^O\\d+$/.test(tag)) el = d.querySelectorAll(".oprow.spot-row")[Number(tag.slice(1)) - 1];
  else if (!el && tag === "Op") el = [...d.querySelectorAll("h2")].find(h => /Operator/.test(h.textContent));
  if (!el) return;
  const list = el.closest(".list");
  if (list && list.scrollHeight > list.clientHeight + 1) list.scrollTo({top: el.offsetTop - 20, behavior: "smooth"});
  const f = $("#report"), bar = $(".reportbar").getBoundingClientRect().height;
  const y = f.getBoundingClientRect().top + scrollY + (list ? list.getBoundingClientRect().top : el.getBoundingClientRect().top) - bar - 12;
  window.scrollTo({top: y, behavior: "smooth"});
  el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 2400);
}
// showRow:end
async function ask() {
  const code = localStorage.getItem(CODE_KEY), q = askQ.value.trim(), s = slug();
  if (!code) { askLock(); $("#askcode").focus(); return; }
  if (!q || !s || busy) return;
  // Follow-ups: the last answered turns on this same report go back with the question.
  const history = chat.filter(t => t.slug === s && t.a && !t.err).slice(-4).map(t => ({q: t.q, a: t.a}));
  const turn = {slug: s, label: reportLabel(), side: state.side, map: state.map, q, pending: true};
  chat.push(turn); busy = true; askQ.value = ""; drawChat();
  const t0 = performance.now();
  const tick = setInterval(() => { const el = document.getElementById("asktimer"); if (el) el.textContent = secs(performance.now() - t0); }, 100);
  try {
    const r = await fetch("api/ask", {method: "POST", headers: {"content-type": "application/json"},
                                      body: JSON.stringify({slug: s, question: q, code, history})});
    const d = await r.json().catch(() => ({error: "No answer from the server."}));
    if (r.status === 401) { localStorage.removeItem(CODE_KEY); askLock(); }
    if (r.ok) Object.assign(turn, {a: d.answer, model: d.model});
    else Object.assign(turn, {err: d.error || "Something went wrong.", why: d.tried || []});
  } catch (e) { Object.assign(turn, {err: "The assistant could not be reached.", why: []}); }
  clearInterval(tick);
  turn.s = performance.now() - t0; delete turn.pending; busy = false;
  save(); drawChat(); askQ.focus();
}
// ---- One-click documents: a game plan for the staff, the brief for the players in their language ----
const DOC = {plan: {en: "Game plan", fr: "Plan de jeu", es: "Plan de juego", pt: "Plano de jogo"},
             brief: {en: "Player brief", fr: "Brief joueurs", es: "Brief para jugadores", pt: "Briefing dos jogadores"}};
// docHtml:start
const DOC_HEADS = {PREPARE: {en: "Prepare for", fr: "À préparer", es: "Preparar", pt: "Preparar"},
                   WATCH: {en: "Watch", fr: "À surveiller", es: "Vigilar", pt: "Observar"},
                   VOD: {en: "Rounds to review", fr: "Rounds à revoir", es: "Rondas para revisar", pt: "Rounds para rever"},
                   HEADLINE: {en: "In short", fr: "En bref", es: "En resumen", pt: "Em resumo"},
                   SETUPS: {en: "Their set-ups", fr: "Leurs set-ups", es: "Sus set-ups", pt: "Os set-ups deles"},
                   OPERATOR: {en: "Operator", fr: "Operator", es: "Operator", pt: "Operator"}};
const docEscape = value => String(value).replace(/[&<>"']/g, ch => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[ch]));
const docCites = value => docEscape(value).replace(/\\[([A-Za-z]*\\d+|Op)\\]/g,
  '<button type="button" class="cite" data-tag="$1">$1</button>');
function docHtml(text, lang) {
  const out = []; let list = false;
  for (const raw of String(text).split("\\n")) {
    const line = raw.trim();
    if (!line) continue;
    const heading = line.replace(/^[#*\\s]+|[*\\s]+$/g, "").replace(/[:\\s]+$/, "").toUpperCase().replace(/SET-UPS/g, "SETUPS");
    if (DOC_HEADS[heading]) {
      if (list) { out.push("</ul>"); list = false; }
      out.push("<h3>" + docEscape(DOC_HEADS[heading][lang] || DOC_HEADS[heading].en) + "</h3>"); continue;
    }
    const item = line.match(/^[-•*]\\s+(.*)$/);
    if (item) {
      if (!list) { out.push("<ul>"); list = true; }
      out.push("<li>" + docCites(item[1].replace(/\\*\\*/g, "")) + "</li>");
    } else {
      if (list) { out.push("</ul>"); list = false; }
      out.push("<p>" + docCites(line) + "</p>");
    }
  }
  if (list) out.push("</ul>");
  return out.join("");
}
// docHtml:end
const LANG_KEY = "carryover-lang", LANGUAGES = ["en", "fr", "es", "pt"];
const langSelects = [...document.querySelectorAll(".doclang-select")];
const savedLang = localStorage.getItem(LANG_KEY);
let docLanguage = LANGUAGES.includes(savedLang) ? savedLang : (LANGUAGES.slice(1).find(l => (navigator.language || "").startsWith(l)) || "en");
langSelects.forEach(select => { select.value = docLanguage; });
const docViews = {plan: {slug:null, written:false, busy:false, token:0}, brief: {slug:null, written:false, busy:false, token:0}};
let docReportSlug = null;
function docPanel(task) { return document.querySelector('.docpanel[data-task="' + task + '"]'); }
function docCacheKey(s, task, lang) { return "carryover-doc|" + s + "|" + task + "|" + lang; }
function docNode(task, kind) { return document.querySelector('[data-' + kind + '="' + task + '"]'); }
function updateDocContexts() {
  document.querySelectorAll(".docpanel .docctx").forEach(el => { el.textContent = "On: " + reportLabel(); });
}
function showDoc(task, d, lang, ms) {
  const view = docViews[task];
  view.written = true;
  docNode(task, "intro").hidden = true;
  docNode(task, "title").textContent = DOC[task][lang];
  docNode(task, "body").innerHTML = docHtml(d.answer || "", lang);
  docNode(task, "foot").textContent = "Written by " + (d.model === "Gemini" ? "Gemini" : "a free model on OpenRouter") + " in " + secs(ms || 0) +
    " from this report; numbers checked. Counter ideas are suggestions, not tested plays.";
  docNode(task, "paper").hidden = false;
  docNode(task, "write").hidden = true;
  docNode(task, "print").hidden = false; docNode(task, "copy-doc").hidden = false;
}
function showDocError(task, lang, message, tried = []) {
  docViews[task].written = false;
  docNode(task, "intro").hidden = false;
  docNode(task, "title").textContent = DOC[task][lang];
  docNode(task, "body").innerHTML = '<p class="err">' + escHtml(message) + "</p>" +
    (tried.length ? '<ul class="why">' + tried.map(reason => "<li>" + escHtml(reason) + "</li>").join("") + "</ul>" : "");
  docNode(task, "foot").textContent = "";
  docNode(task, "paper").hidden = false;
  docNode(task, "write").hidden = false;
  docNode(task, "print").hidden = true; docNode(task, "copy-doc").hidden = true;
}
function readCachedDoc(task, s, lang) {
  const kept = sessionStorage.getItem(docCacheKey(s, task, lang)); if (!kept) return false;
  try { const d = JSON.parse(kept); if (d && typeof d.answer === "string") { showDoc(task, d, lang, d.s); return true; } }
  catch (e) { sessionStorage.removeItem(docCacheKey(s, task, lang)); }
  return false;
}
function resetDocument(task, s) {
  const view = docViews[task], panel = docPanel(task);
  view.token++; view.slug = s; view.written = false; view.busy = false;
  docNode(task, "write").hidden = false; docNode(task, "write").disabled = false; docNode(task, "write").textContent = "Write it";
  docNode(task, "intro").hidden = false;
  docNode(task, "print").hidden = true; docNode(task, "copy-doc").hidden = true;
  docNode(task, "paper").hidden = true; docNode(task, "body").textContent = ""; docNode(task, "foot").textContent = "";
  docNode(task, "title").textContent = DOC[task][docLanguage];
  panel.removeAttribute("data-print");
  if (s) readCachedDoc(task, s, docLanguage);
}
function resetDocuments(s) {
  updateDocContexts();
  if (docReportSlug === s) return;
  docReportSlug = s;
  for (const task of ["plan", "brief"]) resetDocument(task, s);
}
function ensureDocument(task) {
  const s = slug();
  if (docReportSlug !== s) resetDocuments(s);
  else if (docViews[task].slug !== s) resetDocument(task, s);
  updateDocContexts();
  if (s && !docViews[task].written) readCachedDoc(task, s, docLanguage);
}
function hasCachedDocument(task, s) {
  const prefix = "carryover-doc|" + s + "|" + task + "|";
  for (let i = 0; i < sessionStorage.length; i++) if (sessionStorage.key(i).startsWith(prefix)) return true;
  return false;
}
async function makeDoc(task) {
  const code = localStorage.getItem(CODE_KEY), s = slug(), lang = docLanguage, view = docViews[task];
  if (!code) { askLock(); $("#askcode").focus(); return; }
  if (!s || view.busy) return;
  ensureDocument(task);
  if (readCachedDoc(task, s, lang)) return;
  const token = ++view.token, cacheKey = docCacheKey(s, task, lang), body = docNode(task, "body"), write = docNode(task, "write");
  view.busy = true; write.disabled = true; write.textContent = "Writing…";
  docNode(task, "print").hidden = true; docNode(task, "copy-doc").hidden = true;
  docNode(task, "paper").hidden = false; docNode(task, "title").textContent = DOC[task][lang];
  body.innerHTML = '<div class="wait">Writing from the report <span class="timer" data-timer="' + task + '">0.0 s</span></div>';
  docNode(task, "foot").textContent = "";
  const t0 = performance.now();
  const tick = setInterval(() => { const timer = docNode(task, "timer"); if (timer) timer.textContent = secs(performance.now() - t0); }, 100);
  try {
    const r = await fetch("api/ask", {method: "POST", headers: {"content-type": "application/json"},
                                      body: JSON.stringify({slug: s, code, task, lang})});
    const d = await r.json().catch(() => ({error: "No answer from the server."}));
    if (r.status === 401) { localStorage.removeItem(CODE_KEY); askLock(); }
    if (!r.ok) {
      if (view.token === token && view.slug === s && docLanguage === lang)
        showDocError(task, lang, d.error || "Something went wrong.", d.tried || []);
    } else {
      d.s = performance.now() - t0; sessionStorage.setItem(cacheKey, JSON.stringify(d));
      if (view.token === token && view.slug === s) {
        view.written = true;
        if (slug() === s && docLanguage === lang) showDoc(task, d, lang, d.s);
      }
    }
  } catch (e) {
    if (view.token === token && view.slug === s && docLanguage === lang) showDocError(task, lang, "The assistant could not be reached.");
  } finally {
    clearInterval(tick);
    if (view.token === token) {
      view.busy = false; write.disabled = false; write.textContent = "Write it"; write.hidden = view.written;
      if (view.slug === s && view.written && docLanguage !== lang) makeDoc(task);
    }
  }
}
for (const select of langSelects) select.addEventListener("change", e => {
  const lang = e.target.value; if (!LANGUAGES.includes(lang)) return;
  docLanguage = lang; localStorage.setItem(LANG_KEY, lang); langSelects.forEach(other => { other.value = lang; });
  for (const task of ["plan", "brief"]) {
    const view = docViews[task], s = slug();
    docNode(task, "title").textContent = DOC[task][lang];
    if (view.slug === s && (view.written || hasCachedDocument(task, s))) { view.written = true; makeDoc(task); }
  }
});
askPanel.addEventListener("click", async e => {
  const write = e.target.closest("[data-write]");
  if (write) { makeDoc(write.dataset.write); return; }
  const copy = e.target.closest("[data-copy-doc]");
  if (copy) {
    const task = copy.dataset.copyDoc, text = docNode(task, "title").textContent + " · On: " + reportLabel() + "\\n\\n" + docNode(task, "body").innerText;
    try { await navigator.clipboard.writeText(text); copy.textContent = "Copied"; } catch (err) { copy.textContent = "Select to copy"; }
    setTimeout(() => { copy.textContent = "Copy"; }, 1800); return;
  }
  const print = e.target.closest("[data-print]");
  if (print) {
    document.querySelectorAll(".docpanel").forEach(panel => panel.removeAttribute("data-print"));
    docPanel(print.dataset.print).setAttribute("data-print", "true"); document.body.classList.add("docprint"); window.print(); return;
  }
  const cite = e.target.closest(".docbody .cite");
  if (cite) { if (innerWidth <= 700) askToggle(false); showRow(cite.dataset.tag); }
});
window.addEventListener("afterprint", () => {
  document.body.classList.remove("docprint"); document.querySelectorAll(".docpanel").forEach(panel => panel.removeAttribute("data-print"));
});
fetch("api/ask").then(r => r.ok ? r.json() : {}).then(d => {
  if (d.enabled) $("#askbar").hidden = false;
  $("#heroask").hidden = $("#askbar").hidden;
}).catch(() => {});
state = fromSlug(location.hash.slice(1)) || fromSlug(MENU.case) || {mode:"roster", who:null, side:"defense", map:null, agents:true};
if (!state.who) state.who = options()[0][0];
selectAiTab(activeAiTab);
load(Boolean(location.hash.slice(1)));
const linked = Boolean(fromSlug(location.hash.slice(1)));
if (linked) $(".picker").scrollIntoView({block: "start"});
$("#heroopen").addEventListener("click", () => {
  const s = fromSlug(MENU.case); if (s) { state = s; load(); }
  $(".reportarea").scrollIntoView({behavior: "smooth", block: "start"});
});
$("#heroask").addEventListener("click", () => askToggle(true));
// A copied report link pasted into this same tab changes only the address: open that report.
addEventListener("hashchange", () => { const s = fromSlug(location.hash.slice(1)); if (s) { state = s; load(); } });
</script>
<script>__THEMEJS__</script>
</body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="build only the case study and this many other reports (quick check)")
    ap.add_argument("--resume", action="store_true", help="keep report pages already built")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fresh", action="store_true", help="recompute every report instead of re-rendering kept ones")
    a = ap.parse_args()
    build(a.limit, a.resume, a.workers, a.fresh)
