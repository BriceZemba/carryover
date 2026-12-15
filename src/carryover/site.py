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

import pandas as pd

from . import backtest, config, habits, maps, scout, utility

OUT = config.CACHE_DIR / "site"
DATA = config.CACHE_DIR / "site_data"  # computed reports, kept out of the site so a restyle only re-renders
MIN_ROUNDS = 20         # rounds on a map and side before a report is listed
SIDES = {"defender": "defense", "attacker": "attack"}
MIN_FLOOR_CELLS = 8000  # maps with too few positions on record for a whole floor plan (Summit, new in 2026) are left out
LINEUP_KEEP = 4         # a series belongs to the current lineup when it has at least 4 of its 5 latest players
CASE = "roster-3429-2026-07-13-lotus-agents"  # opened by default: the Cloud9 GC case study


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
        last = cur.sort_values("date").series_id.iloc[-1]
        lineup = sorted({str(names.get(p, p)) for p in cur[cur.series_id == last].player_id}, key=str.lower)
        for map_name, n in _rounds_by_map(cur).items():
            if n >= MIN_ROUNDS and _drawable(map_name):
                out.append({"kind": "team", "side": side, "slug": _slug("team", str(team_id), map_name) + tail,
                            "team_id": str(team_id),
                            "team": str(teams.get(team_id, team_id)), "map": map_name, "after": start,
                            "rounds": int(n), "latest": g.date.max(), "players": lineup})
    for c in backtest.cohorts():
        after = pr[(pr.team_id == c["team_id"]) & (pr.date >= c["start"])]
        for map_name, n in _rounds_by_map(after).items():
            if n < MIN_ROUNDS or not _drawable(map_name):
                continue
            on_map = after[after["map"] == map_name]
            first = on_map.sort_values("date").series_id.iloc[0]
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
    if e["kind"] == "team":
        return scout.team_report(e["team_id"], e["map"], after=e["after"], side=e["side"],
                                 period="from matches with their current lineup (4 or more of its 5 players)")
    return scout.roster_report(e["players"], e["map"], e["before"], check_team=e["team_id"], agents=e["agents"],
                               side=e["side"])


def _menu(entries: list[dict]) -> dict:
    """What the coach page needs to fill its pickers; nothing else."""
    teams, rosters = {}, {}
    for e in entries:
        side = SIDES[e["side"]]
        if e["kind"] == "team":
            t = teams.setdefault(e["team_id"], {"name": e["team"], "latest": e["latest"], "players": e["players"], "maps": {}})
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
    return {"teams": teams, "rosters": rosters, "case": CASE, "trust": trust}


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
    return e, scout.render(rep, floor_href=f"../floors/{e['map']}.png", embedded=True, method_href="../method.html")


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
    print(f"{len(done)} reports kept, {len(todo)} to build with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (e, page) in enumerate(pool.map(_one, todo, chunksize=4), 1):
            if page:
                (OUT / "r" / f"{e['slug']}.html").write_text(page, encoding="utf-8")
                done.append(e)
            if i % 25 == 0:
                print(f"{i}/{len(todo)} built, {time.time() - t0:.0f} s", flush=True)
    order = {e["slug"]: k for k, e in enumerate(entries)}
    done.sort(key=lambda e: order[e["slug"]])
    menu = _menu(done)
    (OUT / "index.html").write_text(index_page(menu), encoding="utf-8")
    (OUT / "method.html").write_text(method_page(), encoding="utf-8")
    (OUT / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
    (OUT / "vercel.json").write_text(json.dumps({
        "headers": [{"source": "/(.*)", "headers": [{"key": "X-Robots-Tag", "value": "noindex, nofollow"}]}],
    }, indent=2), encoding="utf-8")
    print(f"{len(done)} reports in {OUT} ({time.time() - t0:.0f} s)")


def index_page(menu: dict) -> str:
    built = date.today().strftime("%d %b %Y").lstrip("0")
    return (INDEX.replace("__MENU__", json.dumps(menu, separators=(",", ":"))).replace("__BUILT__", html.escape(built))
            .replace("__FONTS__", scout.FONTS).replace("__THEMEHEAD__", scout.THEME_HEAD)
            .replace("__THEMETOGGLE__", scout.THEME_TOGGLE).replace("__THEMEJS__", scout.THEME_JS))



def method_page() -> str:
    """How the numbers are made: one page for the whole site, linked from the coach page and every report."""
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in scout.method_notes())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>How the numbers are made · Carryover</title>{scout.THEME_HEAD}{scout.FONTS}<style>{scout.CSS}
.doc {{ max-width:820px; }} .doc h2 {{ margin-top:40px; }} .doc p, .doc li {{ color:var(--ink-2); }}
.doc ul {{ padding-left:20px; }} .doc li {{ margin:8px 0; }} .doc a {{ color:var(--ink); }}
.back {{ display:inline-flex; align-items:center; min-height:44px; font-weight:500; color:var(--ink); }}
</style></head>
<body>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>{scout.THEME_TOGGLE}</header>
<main class="doc">
<a class="back" href="./">&larr; Back to the coach page</a>
<h1>How the numbers are made</h1>
<p class="subtitle">The same method builds every report on this site. Each report lists the matches it rests on under
"Data behind this page", and its own trust figures under "How far to trust it".</p>
<h2>Data</h2>
<p>Official GRID esports data provided for the Cloud9 x JetBrains hackathon: VCT Americas 2025, Masters Toronto 2025 and
Game Changers 2025-2026. An established team is read from the matches of its current lineup (4 or more of its 5 players);
a new roster from each player's matches on their previous teams, before the date the roster first played.</p>
<h2>Set-ups, the league reference and the Operator</h2>
<ul>{notes}</ul>
<h2>Trust figures</h2>
<p>Two measurements, both on the team changes of 2026. A held-out evaluation of those changes measures how much of a player's habit survives a move, against players who stayed. A backtest on the
rosters reshuffled in 2026 rebuilds each roster's report from the players' history before its first match, then checks it
against what the new team actually ran, on each side. The figures shown on a report are the ones that apply to it.</p>
<h2>What is shown, and what is not</h2>
<p>Only aggregates: a set-up is drawn as one marker with its spread, never as individual casts, and an Operator angle
is drawn between two named locations. This demo is removed after the judging period.</p>
<p>Carryover isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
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
.search { position:relative; flex:1 1 300px; max-width:440px; }
.search input { width:100%; min-height:44px; border:1px solid var(--line); border-radius:7px; background:var(--bg);
  padding:0 44px 0 12px; font-size:16px; }
.search input::placeholder { color:var(--ink-3); }
.search kbd { position:absolute; right:10px; top:50%; transform:translateY(-50%); font:500 13px var(--body); color:var(--ink-3);
  border:1px solid var(--line); border-radius:4px; padding:1px 7px; pointer-events:none; }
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
.lede { color:var(--ink-2); font-size:17px; margin:14px 0 26px; max-width:68ch; }
.steps { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:0; margin:0 0 22px; padding:0;
  border-top:1px solid var(--line); border-bottom:1px solid var(--line); counter-reset:step; }
.steps li { padding:14px 20px 14px 0; counter-increment:step; display:grid; grid-template-columns:30px minmax(0,1fr); gap:0 10px; }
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
.seg button:hover:not(:disabled) { background:var(--steel-2); }
.seg button[aria-pressed="true"] { background:var(--ink); color:var(--bg); }
.seg button:disabled { opacity:.35; cursor:default; }
select { width:100%; min-height:48px; font-size:16px; color:var(--ink); background:var(--bg); border:1px solid var(--line);
  border-radius:7px; padding:0 12px; }
.maps { display:flex; flex-wrap:wrap; gap:6px; }
.maps button { min-height:46px; padding:0 14px; border:1px solid var(--line); border-radius:7px; background:var(--bg); cursor:pointer;
  font-weight:500; }
.maps button small { color:var(--ink-3); font-weight:400; margin-left:6px; font-size:13px; }
.maps button .own { color:var(--own); font-weight:600; margin-left:6px; font-size:13px; }
.maps button[aria-pressed="true"] .own { color:inherit; }
.group > span .key { color:var(--ink-3); font-weight:400; } .group > span .key b { color:var(--own); font-weight:600; }
.actions { display:flex; gap:10px; align-items:flex-start; }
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
footer { background:var(--steel); margin-top:24px; }
footer .wrap { padding-top:28px; padding-bottom:40px; color:var(--ink-2); font-size:15px; }
footer p { margin:0 0 10px; max-width:95ch; } footer b { color:var(--ink); }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style></head>
<body>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>
<div class="search" role="search">
  <input id="q" type="search" autocomplete="off" spellcheck="false" placeholder="Find a team or a player"
    aria-label="Find a team or a player" role="combobox" aria-expanded="false" aria-controls="results" aria-autocomplete="list">
  <kbd aria-hidden="true">/</kbd><ul class="results" id="results" role="listbox" hidden></ul></div>
<div class="tools">__THEMETOGGLE__<a href="method.html">How the numbers are made</a></div></header>
<section class="wrap intro">
  <h1>Where will they set up, and who holds the Operator?</h1>
  <p class="lede">Pick an opponent, a side and a map. For a team that changed players, the report is built from each
  player's history on their previous teams, with the league's standard set-ups as reference and the measured trust beside it.</p>
  <ol class="steps" aria-label="How it works">
    <li><b>Choose the opponent</b><span>A new roster is read from each player's past teams; an established team from its own
      matches. Search by team or player at the top.</span></li>
    <li><b>Read the map</b><span>Coloured markers are their set-ups. <span class="own">Their own</span> means other teams
      rarely do it: that is what to prepare for. Grey rings are the league's usual set-ups.</span></li>
    <li><b>Prepare the answer</b><span>Each set-up has a counter idea; the Operator part shows who holds it, the angles and
      the timing. Print the brief for the team.</span></li>
  </ol>
  <div class="picker">
    <div class="group"><span id="model">Opponent</span>
      <div class="seg" id="mode" role="group" aria-labelledby="model">
        <button type="button" data-mode="roster" aria-pressed="true">New roster</button>
        <button type="button" data-mode="team" aria-pressed="false">Established team</button>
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
    <div class="actions"><button type="button" class="copy" id="copy">Copy link to this report</button></div>
  </div>
</section>
<div class="wrap"><iframe id="report" title="Scouting report"></iframe></div>
<footer id="how"><div class="wrap">
  <p><b>How the numbers are made:</b> the data, the method and the trust figures are on their own page,
  <a href="method.html">How the numbers are made</a>. Only aggregates are shown; this demo is removed after the judging period.</p>
  <p>Carryover isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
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
let state = {mode:"roster", who:null, side:"defense", map:null, agents:true};

function options() {
  if (state.mode === "team")
    return Object.entries(MENU.teams).sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(([k, t]) => [k, t.name]);
  return Object.entries(MENU.rosters).sort((a, b) => a[1].team.localeCompare(b[1].team) || a[1].first.localeCompare(b[1].first))
    .map(([k, r]) => [k, `${r.team} · new roster, ${fmt(r.first)}`]);
}
function entry() { return state.mode === "team" ? MENU.teams[state.who] : MENU.rosters[state.who]; }
function cell(e, map) { return e && e.maps[map] ? e.maps[map][state.side] : null; }
function slug() {
  const m = cell(entry(), state.map); if (!m) return null;
  if (state.mode === "team") return m.slug;
  return state.agents ? m.agents_slug : m.day_one_slug;
}
function renderPickers() {
  document.querySelectorAll("#mode button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === state.mode));
  const sel = $("#who");
  sel.innerHTML = options().map(([k, n]) => `<option value="${k}">${n.replace(/</g, "&lt;")}</option>`).join("");
  sel.value = state.who;
  const e = entry();
  $("#whohint").textContent = !e ? "" : state.mode === "team"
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
    const c = cell(e, m), n = state.mode === "team" ? `<small>${c.rounds} rounds</small>` : "";
    const own = state.mode === "team" ? c.own : (state.agents ? c.own_agents : c.own_day_one);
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
      ? `On: only these agents. In the backtest on ${state.side}, ${t.agents} of 'their own' set-ups shown this way were used again.`
      : `Off: day-one view, every agent the players had played. On ${state.side}, ${t.day_one} came true: players often switch agents.`;
  }
}
function load(write = true) {
  renderPickers();
  const s = slug(); if (!s) return;
  const f = $("#report");
  if (!f.src.endsWith("r/" + s + ".html")) f.src = "r/" + s + ".html";
  // The address changes only once the coach picks something (or arrived on a link to a report).
  if (write) history.replaceState(null, "", "#" + s);
}
$("#report").addEventListener("load", e => {
  const frame = e.currentTarget, d = frame.contentDocument; if (!d) return;
  const fit = () => { frame.style.height = d.documentElement.scrollHeight + "px"; };
  fit(); new ResizeObserver(fit).observe(d.body);
  if (window.carryoverTheme) window.carryoverTheme();
});
$("#copy").addEventListener("click", async e => {
  const b = e.currentTarget, url = location.origin + location.pathname + "#" + slug();
  try { await navigator.clipboard.writeText(url); b.textContent = "Link copied"; }
  catch (err) { window.prompt("Copy this link:", url); }
  setTimeout(() => { b.textContent = "Copy link to this report"; }, 2000);
});

// Search: teams by name, players by in-game name, in both modes.
const norm = s => s.normalize("NFD").replace(/[\\u0300-\\u036f]/g, "").toLowerCase();
const INDEX_Q = [];
for (const [k, t] of Object.entries(MENU.teams)) {
  INDEX_Q.push({text: t.name, label: t.name, hint: "Established team", mode: "team", who: k});
  for (const p of t.players || []) INDEX_Q.push({text: p, label: p, hint: `${t.name}, lineup of ${fmt(t.latest)}`, mode: "team", who: k});
}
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
  for (const [k, t] of Object.entries(MENU.teams))
    for (const [m, bySide] of Object.entries(t.maps)) for (const [side, v] of Object.entries(bySide))
      if (v.slug === s) return {mode:"team", who:k, side, map:m, agents:true};
  for (const [k, r] of Object.entries(MENU.rosters))
    for (const [m, bySide] of Object.entries(r.maps)) for (const [side, v] of Object.entries(bySide)) {
      if (v.agents_slug === s) return {mode:"roster", who:k, side, map:m, agents:true};
      if (v.day_one_slug === s) return {mode:"roster", who:k, side, map:m, agents:false};
    }
  return null;
}
state = fromSlug(location.hash.slice(1)) || fromSlug(MENU.case) || {mode:"roster", who:null, side:"defense", map:null, agents:true};
if (!state.who) state.who = options()[0][0];
load(Boolean(location.hash.slice(1)));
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
