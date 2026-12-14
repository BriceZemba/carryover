"""Static site for judges and coaches: a coach page that picks an opponent, a map and (for a new roster) its
agents, and opens the matching pre-built report.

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
MIN_ROUNDS = 20         # defense rounds on a map before a report is listed
MIN_FLOOR_CELLS = 8000  # maps with too few positions on record for a whole floor plan (Summit, new in 2026) are left out
LINEUP_KEEP = 4         # a series belongs to the current lineup when it has at least 4 of its 5 latest players
CASE = "roster-3429-2026-07-13-lotus-agents"  # opened by default: the Cloud9 GC case study


def _slug(*parts: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", "-".join(parts).lower()).strip("-")


def _defense() -> pd.DataFrame:
    pr = habits.player_rounds()
    pr = pr[(pr.side == "defender") & (pr.agent != "")]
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
    pr = _defense()
    teams = utility.team_names()
    names = utility.player_names()
    out = []
    for team_id, g in pr.groupby("team_id"):
        if g.date.max() < "2026":
            continue
        start = lineup_start(g)
        cur = g[g.date >= start]
        for map_name, n in _rounds_by_map(cur).items():
            if n >= MIN_ROUNDS and _drawable(map_name):
                out.append({"kind": "team", "slug": _slug("team", str(team_id), map_name), "team_id": str(team_id),
                            "team": str(teams.get(team_id, team_id)), "map": map_name, "after": start,
                            "rounds": int(n), "latest": g.date.max()})
    for c in backtest.cohorts():
        after = pr[(pr.team_id == c["team_id"]) & (pr.date >= c["start"])]
        for map_name, n in _rounds_by_map(after).items():
            if n < MIN_ROUNDS or not _drawable(map_name):
                continue
            on_map = after[after["map"] == map_name]
            first = on_map.sort_values("date").series_id.iloc[0]
            agents = sorted(on_map[on_map.series_id == first].agent.unique())
            base = {"kind": "roster", "team_id": str(c["team_id"]), "team": str(teams.get(c["team_id"], c["team_id"])),
                    "map": map_name, "before": c["start"], "players": [str(p) for p in c["players"]],
                    "player_names": [str(names.get(p, p)) for p in c["players"]], "first_agents": agents,
                    "rounds_after": int(n)}
            slug = _slug("roster", str(c["team_id"]), c["start"], map_name)
            out.append({**base, "slug": slug, "agents": None})
            out.append({**base, "slug": slug + "-agents", "agents": agents})
    return out


def build_report(e: dict) -> scout.Report:
    if e["kind"] == "team":
        return scout.team_report(e["team_id"], e["map"], after=e["after"],
                                 period="from matches with their current lineup (4 or more of its 5 players)")
    return scout.roster_report(e["players"], e["map"], e["before"], check_team=e["team_id"], agents=e["agents"])


def _menu(entries: list[dict]) -> dict:
    """What the coach page needs to fill its pickers; nothing else."""
    teams, rosters = {}, {}
    for e in entries:
        if e["kind"] == "team":
            t = teams.setdefault(e["team_id"], {"name": e["team"], "latest": e["latest"], "maps": {}})
            t["maps"][e["map"]] = {"slug": e["slug"], "rounds": e["rounds"], "since": e["after"]}
        else:
            key = f'{e["team_id"]}|{e["before"]}'
            r = rosters.setdefault(key, {"team": e["team"], "first": e["before"], "players": e["player_names"],
                                         "maps": {}})
            m = r["maps"].setdefault(e["map"], {"agents": e["first_agents"], "rounds_after": e["rounds_after"]})
            m["agents_slug" if e["agents"] else "day_one_slug"] = e["slug"]
    bt = pd.read_parquet(config.CACHE_DIR / habits.DERIVED / "report_backtest.parquet").sum(numeric_only=True)
    trust = {"agents": f"{bt.added_used / bt.added_n:.0%}", "day_one": f"{bt.x_own_used / bt.x_own_n:.0%}"}
    return {"teams": teams, "rosters": rosters, "case": CASE, "trust": trust}


def _one(e: dict) -> tuple[dict, str | None]:
    """Build one report page (runs in a worker process)."""
    try:
        rep = build_report(e)
    except SystemExit as err:  # unknown name or no data: left out of the menu
        print(f"skip {e['slug']}: {err}", flush=True)
        return e, None
    if not rep.items:
        return e, None
    return e, scout.render(rep, floor_href=f"../floors/{e['map']}.png", embedded=True)


def build(limit: int | None = None, resume: bool = False, workers: int = 1) -> None:
    from concurrent.futures import ProcessPoolExecutor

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
    (OUT / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
    (OUT / "vercel.json").write_text(json.dumps({
        "headers": [{"source": "/(.*)", "headers": [{"key": "X-Robots-Tag", "value": "noindex, nofollow"}]}],
    }, indent=2), encoding="utf-8")
    print(f"{len(done)} reports in {OUT} ({time.time() - t0:.0f} s)")


def index_page(menu: dict) -> str:
    built = date.today().strftime("%d %b %Y").lstrip("0")
    return INDEX.replace("__MENU__", json.dumps(menu, separators=(",", ":"))).replace("__BUILT__", html.escape(built))


INDEX = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Carryover · VALORANT defensive utility scouting</title>
<style>
:root { --bg:#0f1012; --panel:#17191c; --panel-2:#1d2024; --line:#2a2e34; --text:#e9ebee; --text-2:#a3a9b1;
  --text-3:#727982; --accent:#f2c14e; --font:"Inter","Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; }
html, body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 var(--font); -webkit-font-smoothing:antialiased; }
.top { display:flex; align-items:center; justify-content:space-between; padding:14px 32px; border-bottom:1px solid var(--line); }
.brand { font-weight:700; letter-spacing:.14em; font-size:12px; }
.brand span { color:var(--text-3); font-weight:500; letter-spacing:.06em; margin-left:10px; }
.top a { color:var(--text-2); font-size:12px; text-decoration:none; margin-left:18px; }
.top a:hover { color:var(--text); }
.setup { max-width:1376px; margin:0 auto; padding:28px 32px 8px; }
h1 { font-size:24px; line-height:1.25; margin:0 0 4px; letter-spacing:-.01em; }
.lede { color:var(--text-2); margin:0 0 22px; max-width:820px; }
.steps { display:grid; grid-template-columns: 220px minmax(260px, 1.4fr) minmax(260px, 1.6fr); gap:14px; }
.step { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px 16px; min-width:0; }
.step.wide { grid-column: 1 / -1; }
.label { display:flex; align-items:center; gap:8px; font-size:11px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--text-3); margin-bottom:10px; font-weight:600; }
.label b { display:inline-grid; place-items:center; width:18px; height:18px; border-radius:50%; background:var(--panel-2);
  border:1px solid var(--line); color:var(--text-2); font-size:10px; letter-spacing:0; }
.seg { display:flex; flex-direction:column; gap:6px; }
.seg button, .maps button { font:inherit; color:var(--text-2); background:var(--panel-2); border:1px solid var(--line);
  border-radius:7px; padding:8px 11px; text-align:left; cursor:pointer; }
.seg button small { display:block; color:var(--text-3); font-size:12px; }
.seg button[aria-pressed="true"], .maps button[aria-pressed="true"] { color:var(--text); border-color:#59606a;
  background:#23272c; box-shadow: inset 3px 0 0 var(--accent); }
.seg button:hover, .maps button:hover:not(:disabled) { color:var(--text); }
select { width:100%; font:inherit; color:var(--text); background:var(--panel-2); border:1px solid var(--line);
  border-radius:7px; padding:9px 10px; }
.hint { color:var(--text-3); font-size:12px; margin-top:8px; }
.maps { display:flex; flex-wrap:wrap; gap:6px; }
.maps button { padding:7px 12px; }
.maps button small { color:var(--text-3); margin-left:6px; font-size:11px; }
.agents { display:flex; gap:10px; align-items:flex-start; margin-top:12px; padding-top:12px; border-top:1px solid var(--line); }
.agents[hidden] { display:none; }
.switch { position:relative; width:34px; height:20px; flex:none; margin-top:2px; }
.switch input { opacity:0; width:0; height:0; }
.switch span { position:absolute; inset:0; background:var(--panel-2); border:1px solid var(--line); border-radius:20px; cursor:pointer; }
.switch span::after { content:""; position:absolute; top:3px; left:3px; width:12px; height:12px; border-radius:50%;
  background:var(--text-3); transition:transform .15s; }
.switch input:checked + span { background:#3a3220; border-color:var(--accent); }
.switch input:checked + span::after { transform:translateX(14px); background:var(--accent); }
.agents .t { color:var(--text); } .agents .d { color:var(--text-3); font-size:12px; }
.frame { max-width:1376px; margin:0 auto; padding:0 32px; }
iframe { display:block; width:100%; border:0; min-height:900px; }
.empty { max-width:1376px; margin:24px auto; padding:0 32px; color:var(--text-3); }
footer { max-width:1376px; margin:0 auto; padding:18px 32px 40px; color:var(--text-3); font-size:12px; border-top:1px solid var(--line); }
footer p { margin:4px 0; }
@media (max-width: 900px) { .steps { grid-template-columns: 1fr; } .setup, footer { padding-left:16px; padding-right:16px; } }
</style></head>
<body>
<header class="top"><div class="brand">CARRYOVER<span>Defensive utility scouting · VALORANT</span></div>
<nav><a href="#how">How the numbers are made</a></nav></header>
<section class="setup">
  <h1>Where will they set up on defense?</h1>
  <p class="lede">Pick an opponent and a map. For a team that changed players, the report is built from each player's
  history on their previous teams, with the league's standard set-ups as reference and the measured trust next to it.</p>
  <div class="steps">
    <div class="step"><div class="label"><b>1</b>Opponent type</div>
      <div class="seg" id="mode">
        <button type="button" data-mode="roster" aria-pressed="true">New roster<small>Team that changed players</small></button>
        <button type="button" data-mode="team" aria-pressed="false">Established team<small>Current lineup's matches</small></button>
      </div></div>
    <div class="step"><div class="label"><b>2</b>Opponent</div>
      <select id="who" aria-label="Opponent"></select>
      <div class="hint" id="whohint"></div></div>
    <div class="step"><div class="label"><b>3</b>Map</div>
      <div class="maps" id="maps"></div>
      <div class="agents" id="agentsbox" hidden>
        <label class="switch"><input type="checkbox" id="agents"><span></span></label>
        <div><div class="t" id="agentst"></div><div class="d" id="agentsd"></div></div>
      </div></div>
  </div>
</section>
<div class="frame"><iframe id="report" title="Scouting report"></iframe></div>
<footer id="how">
  <p><b style="color:var(--text-2)">How the numbers are made.</b> Official GRID esports data provided for the Cloud9 x JetBrains
  hackathon (VCT Americas 2025, Masters Toronto 2025, Game Changers 2025-2026). A set-up groups casts of one placeable ability
  within 3 m; shares are rounds with a cast out of defense rounds with that agent. Trust figures come from a held-out
  evaluation of 2026 team changes and a backtest on 40 rosters reshuffled in 2026. Only aggregates are shown; this demo is
  removed after the judging period.</p>
  <p>Carryover isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
  involved in producing or managing Riot Games properties. Riot Games, VALORANT and all associated properties are trademarks
  or registered trademarks of Riot Games, Inc. Floor plans are drawn from player positions; no game art is used.
  Built __BUILT__.</p>
</footer>
<script>
const MENU = __MENU__;
const $ = s => document.querySelector(s);
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const fmt = d => { const [y, m, day] = d.slice(0, 10).split("-"); return `${+day} ${MONTHS[+m - 1]} ${y}`; };
const title = s => s.charAt(0).toUpperCase() + s.slice(1);
let state = {mode:"roster", who:null, map:null, agents:true};

function options() {
  if (state.mode === "team")
    return Object.entries(MENU.teams).sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(([k, t]) => [k, t.name]);
  return Object.entries(MENU.rosters).sort((a, b) => a[1].team.localeCompare(b[1].team) || a[1].first.localeCompare(b[1].first))
    .map(([k, r]) => [k, `${r.team} · new roster, ${fmt(r.first)}`]);
}
function entry() { return state.mode === "team" ? MENU.teams[state.who] : MENU.rosters[state.who]; }
function slug() {
  const e = entry(); if (!e || !e.maps[state.map]) return null;
  const m = e.maps[state.map];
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
  const maps = Object.keys(e.maps).sort();
  if (!maps.includes(state.map)) state.map = maps[0];
  $("#maps").innerHTML = maps.map(m => {
    const n = state.mode === "team" ? `<small>${e.maps[m].rounds} rounds</small>` : "";
    return `<button type="button" data-map="${m}" aria-pressed="${m === state.map}">${title(m)}${n}</button>`;
  }).join("");
  const box = $("#agentsbox");
  box.hidden = state.mode !== "roster";
  if (state.mode === "roster") {
    const m = e.maps[state.map];
    $("#agents").checked = state.agents;
    $("#agentst").textContent = "Agents from their first match: " + m.agents.map(title).join(", ");
    $("#agentsd").textContent = state.agents
      ? `On: only these agents. In the backtest, ${MENU.trust.agents} of 'their own' set-ups shown this way were used again.`
      : `Off: day-one view, every agent the players had played. ${MENU.trust.day_one} came true: players often switch agents.`;
  }
}
function load() {
  renderPickers();
  const s = slug(); if (!s) return;
  const f = $("#report");
  if (!f.src.endsWith("r/" + s + ".html")) f.src = "r/" + s + ".html";
  history.replaceState(null, "", "#" + s);
}
$("#report").addEventListener("load", e => {
  const d = e.target.contentDocument; if (!d) return;
  const fit = () => { e.target.style.height = d.documentElement.scrollHeight + "px"; };
  fit(); new ResizeObserver(fit).observe(d.body);
});
document.querySelector("#mode").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b || b.dataset.mode === state.mode) return;
  state.mode = b.dataset.mode; state.who = options()[0][0]; load();
});
$("#who").addEventListener("change", e => { state.who = e.target.value; load(); });
$("#maps").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { state.map = b.dataset.map; load(); } });
$("#agents").addEventListener("change", e => { state.agents = e.target.checked; load(); });

function fromSlug(s) {
  for (const [k, t] of Object.entries(MENU.teams))
    for (const [m, v] of Object.entries(t.maps)) if (v.slug === s) return {mode:"team", who:k, map:m, agents:true};
  for (const [k, r] of Object.entries(MENU.rosters))
    for (const [m, v] of Object.entries(r.maps)) {
      if (v.agents_slug === s) return {mode:"roster", who:k, map:m, agents:true};
      if (v.day_one_slug === s) return {mode:"roster", who:k, map:m, agents:false};
    }
  return null;
}
state = fromSlug(location.hash.slice(1)) || fromSlug(MENU.case) || {mode:"roster", who:null, map:null, agents:true};
if (!state.who) state.who = options()[0][0];
load();
</script>
</body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="build only the case study and this many other reports (quick check)")
    ap.add_argument("--resume", action="store_true", help="keep report pages already built")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.limit, a.resume, a.workers)
