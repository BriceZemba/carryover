"""Opponent scouting report: placeable utility on defense, drawn on a floor plan made from positions.

Each report shows two layers for the same map and agents:
  their set-ups      what the subject did (colour), split into "their own" and "also a league standard"
  league standards   what every other team does with those agents (grey rings), as a reference

Two subjects:
  team mode    a team's matches together     python -m carryover.scout --team "Cloud9 GC" --map lotus
  roster mode  a new roster, from each player's own history on any team
               python -m carryover.scout --players sarie,yunie,gia,leelee,marceline --map lotus --before 2026-07-13

Roster mode with --check-team compares the report with what that team then actually did.
Writes one self-contained HTML file (no external assets) under cache/reports/ (git-ignored).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import config, evaluate, habits, maps, utility
from .utility import FAMILIES, PHRASE, SPOT_RADIUS, Spot

REPORTS = config.CACHE_DIR / "reports"
# Categorical slots validated on the dark surface #191919, all pairs (colour-vision deficiency included).
COLORS = {FAMILIES[0]: "#338ced", FAMILIES[1]: "#e76624", FAMILIES[2]: "#00a888"}
FLOOR, FLOOR_EDGE = "#2a2d33", "#3b4048"
MIN_SHARE = 0.15
PER_AGENT = 4  # spots per agent and layer; the report is read agent by agent
SETUP_HABIT = "H4 defense setup utility zone"
MARKER_R = 3.4  # grid units
THIN_SERIES = 3  # fewer series than this on an agent: flagged as thin evidence


# --- selection and comparison -------------------------------------------------------------

def shown(spots: list[Spot]) -> list[Spot]:
    """Spots worth a coach's attention: share above MIN_SHARE, the top PER_AGENT per agent, busiest agent first."""
    keep = [s for s in spots if s.share >= MIN_SHARE]
    weight: dict[str, int] = {}
    for s in keep:
        weight[s.agent] = max(weight.get(s.agent, 0), s.of_rounds)
    out = []
    for agent in sorted(weight, key=lambda a: -weight[a]):
        out += sorted([s for s in keep if s.agent == agent], key=lambda s: -s.share)[:PER_AGENT]
    return out


def _same(a: Spot, b: Spot) -> bool:
    return a.ability == b.ability and math.hypot(a.x - b.x, a.y - b.y) <= 2 * SPOT_RADIUS


def compare(pred: list[Spot], actual: list[Spot]) -> dict:
    """recall: the team's main spots that the prediction had.
    precision: the prediction's spots, for the agents the team actually played, that the team used."""
    p, a = shown(pred), shown(actual)
    played = {s.agent for s in actual}
    p_played = [s for s in p if s.agent in played]
    return {
        "recall": (sum(any(_same(x, y) for y in p) for x in a), len(a)),
        "precision": (sum(any(_same(x, y) for y in actual) for x in p_played), len(p_played)),
        "agents": sorted(played),
    }


# --- report model -------------------------------------------------------------------------

@dataclass
class Item:
    n: int
    spot: Spot
    layer: str  # "own", "standard" (theirs and a league standard), "league" (league only)


@dataclass
class Report:
    kicker: str
    title: str
    subtitle: str
    map_name: str
    items: list[Item]
    agents: list[dict]
    kpis: list[tuple[str, str, str]]
    lead: str
    lead_note: str
    trust: list[tuple[str, str, str]] = field(default_factory=list)
    check: dict | None = None
    evidence: list[str] = field(default_factory=list)


def _items(own: list[Spot], league: list[Spot]) -> list[Item]:
    """Number spots agent by agent: their own set-ups first, then theirs that are standard, then league-only."""
    items, n = [], 0
    agents = list(dict.fromkeys([s.agent for s in own] + [s.agent for s in league]))
    for agent in agents:
        mine = [s for s in own if s.agent == agent]
        ref = [s for s in league if s.agent == agent]
        tagged = [(s, "standard" if any(_same(s, r) for r in ref) else "own") for s in mine]
        tagged.sort(key=lambda t: (t[1] != "own", -t[0].share))
        tagged += [(r, "league") for r in ref if not any(_same(r, s) for s in mine)]
        for s, layer in tagged:
            n += 1
            items.append(Item(n, s, layer))
    return items


def _trust(roster: bool, agents_known: bool = False) -> list[tuple[str, str, str]]:
    """Measured trust, from the held-out evaluation and the roster backtest (cache), as (value, title, text).
    Roster mode gets the roster numbers; team mode only what applies to a team that stayed together."""
    out = []
    bt = config.CACHE_DIR / habits.DERIVED / "report_backtest.parquet"
    if bt.exists() and roster:
        d = pd.read_parquet(bt).sum(numeric_only=True)
        teams = int(pd.read_parquet(bt).team_id.nunique())
        if agents_known:
            out.append((f"{d.added_used / d.added_n:.0%}",
                        "of 'their own' calls came true",
                        f"{int(d.added_used)} of {int(d.added_n)} 'their own' set-ups, for the agents the new team "
                        f"actually played, were used again, across {teams} rosters reshuffled in 2026."))
            out.append((f"{d.recall_both / d.main:.0%}",
                        "of a new roster's main set-ups were in its report",
                        f"{int(d.recall_both)} of {int(d.main)} main set-ups, coloured or grey, once their agents were "
                        "known. The rest are new: re-scout after their first matches."))
        else:
            out.append((f"{d.x_own_used / d.x_own_n:.0%}",
                        "of 'their own' calls came true without knowing their agents",
                        f"{int(d.x_own_used)} of {int(d.x_own_n)} across {teams} rosters reshuffled in 2026: players "
                        f"often switch agents after a move. Set the agents seen in their first match and this rises to "
                        f"{d.added_used / d.added_n:.0%}."))
            out.append((f"{d.x_recall / d.main:.0%}",
                        "of a new roster's main set-ups were in its report",
                        f"{int(d.x_recall)} of {int(d.main)} main set-ups, coloured or grey, before any match; "
                        f"{d.recall_both / d.main:.0%} once their agents are known."))
    if bt.exists() and not roster:
        d = pd.read_parquet(bt).sum(numeric_only=True)
        out.append((f"{d.league_used / d.league_n:.0%}",
                    "of league standards get used",
                    f"{int(d.league_used)} of {int(d.league_n)} grey reference set-ups were run by the teams they were "
                    "shown for (2026 backtest). Grey rings are a fair default when a team has no history on an agent."))
    try:
        b = evaluate.badges()[SETUP_HABIT]
        title = "of set-up scouting value kept after a team change"
        text = (f"Predictive value kept after a move, measured on {b['movers']} players who changed teams in 2026 "
                f"against {b['stayers']} who stayed.")
        text += (" Confirm in their first matches." if roster else
                 " If a player has joined since their latest match here, scout that player's own history.")
        out.append((f"{b['share']:.0%}", title, text))
    except FileNotFoundError:
        pass
    return out


# --- rendering ----------------------------------------------------------------------------

def _uv(map_name: str, x, y):
    u, v = maps.to_minimap(map_name, x, y)
    return np.asarray(u, dtype=float) * maps.GRID, np.asarray(v, dtype=float) * maps.GRID


def _spread(pts: np.ndarray, r: float, iters: int = 80) -> np.ndarray:
    """Nudge markers apart so none overlap; each keeps a leader line to its true position."""
    p = pts.copy()
    for _ in range(iters):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                d = p[j] - p[i]
                dist = math.hypot(*d)
                if dist < 2 * r + 0.6:
                    if dist < 1e-6:
                        d, dist = np.array([1.0, 0.0]), 1.0
                    push = (2 * r + 0.6 - dist) / 2 * d / dist
                    p[i] -= push
                    p[j] += push
                    moved = True
        if not moved:
            break
    return p


def _marker_positions(r: Report) -> tuple[np.ndarray, np.ndarray]:
    """True map positions of the set-ups and where their markers are drawn after de-overlapping."""
    true = np.array([[float(a) for a in _uv(r.map_name, it.spot.x, it.spot.y)] for it in r.items])
    return true, _spread(true, MARKER_R)


def _callout_labels(map_name: str, box, markers: np.ndarray | None = None) -> str:
    """Callout names that touch neither another name nor a marker: moved just above or below when
    needed, skipped when no free place is left."""
    x0, y0, w, h = box
    placed, out = [], []
    marks = [] if markers is None else [(float(u), float(v)) for u, v in markers]
    for c in sorted(maps.callouts(map_name), key=lambda c: c["name"]):
        if c["region"] == "Site":
            continue
        u, v0 = (float(a) for a in _uv(map_name, c["x"], c["y"]))
        if not (x0 <= u <= x0 + w and y0 <= v0 <= y0 + h):
            continue
        half = len(c["name"]) * 1.05
        for v in (v0, v0 + 5.5, v0 - 5.5):
            text_free = not any(abs(u - pu) < half + ph and abs(v - pv) < 3.2 for pu, pv, ph in placed)
            # text is 2.5 units tall with its baseline at v; keep half a unit clear around each marker
            mark_free = not any(abs(u - mu) < half + MARKER_R + 0.5
                                and mv - MARKER_R - 0.5 < v and mv + MARKER_R + 0.5 > v - 2.5
                                for mu, mv in marks)
            if text_free and mark_free:
                placed.append((u, v, half))
                out.append(f'<text class="co" x="{u:.1f}" y="{v:.1f}">{html.escape(c["name"].upper())}</text>')
                break
    return "".join(out)


def _site_letters(map_name: str) -> str:
    """Large site letters under everything, as on a minimap."""
    out = []
    for c in maps.callouts(map_name):
        if c["region"] == "Site":
            u, v = (float(a) for a in _uv(map_name, c["x"], c["y"]))
            out.append(f'<text class="siteletter" x="{u:.1f}" y="{v + 4:.1f}">{html.escape(c["super_region"])}</text>')
    return "".join(out)


def _markers(r: Report) -> str:
    if not r.items:
        return ""
    true, pos = _marker_positions(r)
    out = []
    for it, (tu, tv), (u, v) in zip(r.items, true, pos):
        s = it.spot
        fam = FAMILIES.index(s.family)
        color = COLORS[s.family]
        lead = ""
        if math.hypot(u - tu, v - tv) > 0.8:
            lead = (f'<line class="leader" x1="{tu:.1f}" y1="{tv:.1f}" x2="{u:.1f}" y2="{v:.1f}"/>'
                    f'<circle class="anchor" cx="{tu:.1f}" cy="{tv:.1f}" r="0.7"/>')
        if it.layer == "league":
            body = (f'<circle class="ring" cx="{u:.1f}" cy="{v:.1f}" r="{MARKER_R:.1f}"/>'
                    f'<text class="ringnum" x="{u:.1f}" y="{v + 1.25:.1f}">{it.n}</text>')
            dots = ""
        else:
            # Spread of the set-up as one aggregate halo (75th percentile distance from its centre); individual
            # casts are never drawn, so the page carries no per-round positions.
            pu, pv = _uv(r.map_name, s.points[:, 0], s.points[:, 1])
            spread = float(np.percentile(np.hypot(np.asarray(pu, float) - tu, np.asarray(pv, float) - tv), 75))
            dots = (f'<circle class="halo" cx="{tu:.1f}" cy="{tv:.1f}" r="{max(spread, MARKER_R * 0.6):.1f}" '
                    f'fill="{color}" stroke="{color}"/>')
            body = (f'<circle class="disc{" std" if it.layer == "standard" else ""}" cx="{u:.1f}" cy="{v:.1f}" '
                    f'r="{MARKER_R:.1f}" fill="{color}"/>'
                    f'<text class="discnum" x="{u:.1f}" y="{v + 1.25:.1f}">{it.n}</text>')
        out.append(f'<g class="spot fam{fam} layer-{it.layer}" data-n="{it.n}">{dots}{lead}{body}</g>')
    # Draw league rings first so team markers sit on top.
    out.sort(key=lambda g: "layer-league" not in g)
    return "".join(out)


def _share_bar(s: Spot, layer: str) -> str:
    color = "#8a9099" if layer == "league" else COLORS[s.family]
    return (f'<div class="bar"><span style="width:{min(s.share, 1) * 100:.0f}%;background:{color}"></span></div>'
            f'<div class="frac"><b>{s.share:.0%}</b> <span>{s.rounds}/{s.of_rounds}</span></div>')


def _rows(r: Report) -> str:
    out = []
    by_agent = {a["agent"]: a for a in r.agents}
    current = None
    for it in r.items:
        s = it.spot
        if s.agent != current:
            current = s.agent
            a = by_agent.get(s.agent, {})
            who = a.get("players", "")
            meta = f"{a['rounds']} defense rounds · {a['series']} series" if a.get("rounds") else "no rounds on record"
            thin = ('<span class="thin">Thin evidence</span>'
                    if a.get("rounds") and a["series"] < THIN_SERIES else "")
            out.append(f'<div class="agent"><span class="agent-name">{html.escape(s.agent.title())}{thin}</span>'
                       f'<span class="agent-meta">{html.escape(who)}{" · " if who else ""}{meta}</span></div>')
        band, frac = s.timing
        tag = {"own": '<span class="tag own">Their own</span>',
               "standard": '<span class="tag std">Standard</span>',
               "league": '<span class="tag ref">League</span>'}[it.layer]
        who = "League, all teams" if it.layer == "league" else " / ".join(s.players)
        num = (f'<span class="num ring-num">{it.n}</span>' if it.layer == "league"
               else f'<span class="num" style="background:{COLORS[s.family]}">{it.n}</span>')
        out.append(
            f'<div class="row fam{FAMILIES.index(s.family)} layer-{it.layer}" data-n="{it.n}">'
            f'{num}<div class="what"><div class="ab">{html.escape(s.label)} {tag}</div>'
            f'<div class="sub">{html.escape(who)}</div></div>'
            f'<div class="where"><div>{html.escape(s.callout)}</div><div class="sub">{html.escape(s.near.split(", ")[-1])}</div></div>'
            f'<div class="share">{_share_bar(s, it.layer)}</div>'
            f'<div class="when"><div>{html.escape(band)}</div><div class="sub">{frac:.0%} · {s.series} series</div></div>'
            f"</div>"
        )
    return "".join(out)


def _tooltip_data(r: Report) -> str:
    data = {}
    for it in r.items:
        s = it.spot
        band, frac = s.timing
        data[it.n] = {
            "t": f"{it.n}. {s.label} · {s.agent.title()}",
            "l": s.near,
            "s": f"{s.rounds} of {s.of_rounds} defense rounds ({s.share:.0%})",
            "w": f"{frac:.0%} of casts {band}",
            "p": "League reference, all other teams" if it.layer == "league" else "By " + " / ".join(s.players),
        }
    return json.dumps(data)


CSS = """
:root { --bg:#0f1012; --panel:#17191c; --panel-2:#1d2024; --line:#2a2e34; --text:#e9ebee; --text-2:#a3a9b1;
  --text-3:#727982; --own:#f2c14e; --font:"Inter","Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; }
html { background:var(--bg); }
body { margin:0; color:var(--text); font:14px/1.5 var(--font); font-feature-settings:"tnum" 1, "cv11" 1;
  -webkit-font-smoothing:antialiased; }
.embedded .top { display:none; }
.top { display:flex; align-items:center; justify-content:space-between; padding:14px 32px; border-bottom:1px solid var(--line); }
.brand { font-weight:700; letter-spacing:.14em; font-size:12px; }
.brand span { color:var(--text-3); font-weight:500; letter-spacing:.06em; margin-left:10px; }
.chips { display:flex; gap:8px; }
.chip { font-size:12px; color:var(--text-2); border:1px solid var(--line); border-radius:6px; padding:3px 10px; }
main { max-width:1320px; margin:0 auto; padding:28px 32px 48px; }
.embedded main { max-width:none; padding:8px 0 32px; }
.kicker { color:var(--text-3); text-transform:uppercase; letter-spacing:.1em; font-size:11px; font-weight:600; }
h1 { font-size:28px; line-height:1.2; margin:6px 0 4px; font-weight:650; letter-spacing:-.01em; }
.subtitle { color:var(--text-2); margin:0 0 22px; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--line); border:1px solid var(--line);
  border-radius:10px; overflow:hidden; margin-bottom:18px; }
.kpi { background:var(--panel); padding:14px 18px; }
.kpi .v { font-size:24px; font-weight:650; letter-spacing:-.01em; }
.kpi .l { color:var(--text-2); font-size:12px; }
.kpi .n { color:var(--text-3); font-size:11px; margin-top:2px; }
.lead { background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--own); border-radius:10px;
  padding:14px 18px; margin-bottom:18px; }
.lead p { margin:0; font-size:16px; } .lead .note { color:var(--text-2); font-size:13px; margin-top:6px; }
.grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:18px; align-items:start; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; }
.panel-head { display:flex; justify-content:space-between; align-items:center; padding:12px 16px; border-bottom:1px solid var(--line);
  gap:12px; flex-wrap:wrap; }
.panel-title { font-weight:600; font-size:13px; }
.toggles { display:flex; gap:6px; flex-wrap:wrap; }
.toggle { display:flex; align-items:center; gap:6px; font-size:12px; color:var(--text-2); border:1px solid var(--line);
  border-radius:6px; padding:3px 9px; cursor:pointer; user-select:none; background:var(--panel-2); }
.toggle input { display:none; } .toggle.off { opacity:.4; }
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.dot.ring { border:1.5px dashed #8a9099; width:9px; height:9px; }
.mapwrap { padding:8px; position:sticky; top:12px; }
svg { width:100%; height:auto; display:block; }
.co { font-size:2.5px; fill:#7a818a; text-anchor:middle; letter-spacing:.08px; font-weight:500; }
.siteletter { font-size:13px; fill:#3d424a; text-anchor:middle; font-weight:800; }
.disc { stroke:#17191c; stroke-width:.7; }
.disc.std { stroke:#e9ebee; stroke-width:.45; stroke-dasharray:1 .7; }
.discnum { font-size:3.5px; font-weight:700; fill:#0f1012; text-anchor:middle; pointer-events:none; }
.ring { fill:#17191c; fill-opacity:.55; stroke:#8a9099; stroke-width:.45; stroke-dasharray:1.1 .8; }
.ringnum { font-size:3.2px; font-weight:600; fill:#a3a9b1; text-anchor:middle; pointer-events:none; }
.leader { stroke:#a3a9b1; stroke-width:.25; } .anchor { fill:#a3a9b1; }
.halo { fill-opacity:.13; stroke-opacity:.45; stroke-width:.35; stroke-dasharray:1 .8; }
.spot { cursor:pointer; transition:opacity .15s; }
.dim .spot:not(.hot) { opacity:.18; }
.spot.hot .disc, .spot.hot .ring { stroke:#fff; stroke-width:.8; }
.list .agent { display:flex; justify-content:space-between; align-items:baseline; padding:14px 16px 6px;
  border-top:1px solid var(--line); }
.list .agent:first-child { border-top:0; }
.agent-name { font-weight:650; } .agent-meta { color:var(--text-3); font-size:12px; }
.row { display:grid; grid-template-columns:24px minmax(0,1.55fr) minmax(0,1.1fr) 92px 96px; gap:12px;
  padding:9px 16px; align-items:center; border-radius:6px; margin:0 6px; cursor:default; }
.row:hover, .row.hot { background:var(--panel-2); }
.row.layer-league { color:var(--text-2); }
.num { width:22px; height:22px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:11px; font-weight:700; color:#0f1012; }
.ring-num { border:1.5px dashed #8a9099; color:var(--text-2); }
.ab { font-weight:550; } .sub { color:var(--text-3); font-size:12px; }
.thin { font-size:10.5px; font-weight:600; color:#e76624; border:1px solid rgba(231,102,36,.45); border-radius:4px;
  padding:1px 6px; margin-left:8px; vertical-align:2px; }
.tag { font-size:10.5px; font-weight:600; border-radius:4px; padding:1px 6px; margin-left:6px; vertical-align:1px;
  letter-spacing:.02em; white-space:nowrap; }
.tag.own { background:rgba(242,193,78,.14); color:var(--own); }
.tag.std { background:#262a2f; color:var(--text-2); }
.tag.ref { border:1px dashed #4a5058; color:var(--text-3); }
.bar { height:4px; background:#262a2f; border-radius:2px; overflow:hidden; }
.bar span { display:block; height:100%; border-radius:2px; }
.frac { font-size:12px; margin-top:4px; } .frac span { color:var(--text-3); }
.when { font-size:12.5px; }
.hide { display:none !important; }
.cols { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:18px; margin-top:18px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }
.card .v { font-size:26px; font-weight:650; } .card .t { font-weight:600; margin:2px 0 6px; }
.card p { margin:0; color:var(--text-2); font-size:13px; }
h2 { font-size:13px; text-transform:uppercase; letter-spacing:.1em; color:var(--text-3); margin:30px 0 10px; font-weight:600; }
.check { display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }
.evidence { color:var(--text-2); font-size:13px; padding-left:18px; margin:0; } .evidence li { margin:4px 0; }
.tip { position:fixed; pointer-events:none; background:#0b0c0e; border:1px solid var(--line); border-radius:8px;
  padding:10px 12px; font-size:12.5px; max-width:300px; box-shadow:0 8px 24px rgba(0,0,0,.4); opacity:0; transition:opacity .1s; }
.tip b { display:block; margin-bottom:2px; } .tip .m { color:var(--text-2); }
@media (max-width: 1000px) { .grid, .cols, .check { grid-template-columns:1fr; } .kpis { grid-template-columns:repeat(2,1fr); }
  .mapwrap { position:static; } }
"""

JS = """
const tips = JSON.parse(document.getElementById('tipdata').textContent);
const tip = document.getElementById('tip'), svg = document.querySelector('svg');
function hot(n, on) {
  document.querySelectorAll('[data-n="' + n + '"]').forEach(el => el.classList.toggle('hot', on));
  svg.classList.toggle('dim', on);
}
document.querySelectorAll('.spot, .row').forEach(el => {
  const n = el.dataset.n;
  el.addEventListener('mouseenter', () => hot(n, true));
  el.addEventListener('mouseleave', () => { hot(n, false); tip.style.opacity = 0; });
});
document.querySelectorAll('.spot').forEach(el => el.addEventListener('mousemove', e => {
  const d = tips[el.dataset.n];
  tip.innerHTML = '<b>' + d.t + '</b><div>' + d.l + '</div><div class="m">' + d.s + '</div><div class="m">' + d.w +
    '</div><div class="m">' + d.p + '</div>';
  tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; tip.style.opacity = 1;
}));
document.querySelectorAll('.toggle input').forEach(cb => cb.addEventListener('change', () => {
  cb.parentElement.classList.toggle('off', !cb.checked);
  document.querySelectorAll('.' + cb.dataset.cls).forEach(el => el.classList.toggle('hide', !cb.checked));
}));
"""


def render(r: Report, floor_href: str | None = None, embedded: bool = False) -> str:
    """One self-contained page; for the hosted site the floor plan is a shared file and the page header is left
    to the coach page around it."""
    png, box = maps.floor_png(r.map_name, FLOOR, FLOOR_EDGE)
    x0, y0, w, h = box
    href = floor_href or "data:image/png;base64," + base64.b64encode(png).decode()
    toggles = "".join(
        f'<label class="toggle"><input type="checkbox" checked data-cls="fam{i}">'
        f'<span class="dot" style="background:{COLORS[f]}"></span>{html.escape(f)}</label>'
        for i, f in enumerate(FAMILIES)
    ) + ('<label class="toggle"><input type="checkbox" checked data-cls="layer-league">'
         '<span class="dot ring"></span>League reference</label>')
    kpis = "".join(f'<div class="kpi"><div class="v">{html.escape(v)}</div><div class="l">{html.escape(l)}</div>'
                   f'<div class="n">{html.escape(n)}</div></div>' for v, l, n in r.kpis)
    trust = "".join(f'<div class="card"><div class="v">{html.escape(v)}</div><div class="t">{html.escape(t)}</div>'
                    f"<p>{html.escape(x)}</p></div>" for v, t, x in r.trust)
    check = ""
    if r.check:
        cards = "".join(f'<div class="card"><div class="v">{html.escape(v)}</div><div class="t">{html.escape(t)}</div>'
                        f"<p>{html.escape(x)}</p></div>" for v, t, x in r.check["cards"])
        check = f'<h2>{html.escape(r.check["title"])}</h2><div class="check">{cards}</div>'
    evidence = "".join(f"<li>{html.escape(e)}</li>" for e in r.evidence)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(r.title)} · {r.map_name.title()} · Carryover</title><style>{CSS}</style></head>
<body{' class="embedded"' if embedded else ''}>
<header class="top"><div class="brand">CARRYOVER<span>Scouting report</span></div>
<div class="chips"><span class="chip">{r.map_name.title()}</span><span class="chip">Defense</span><span class="chip">Placeable utility</span></div></header>
<main>
<div class="kicker">{html.escape(r.kicker)}</div>
<h1>{html.escape(r.title)}</h1>
<p class="subtitle">{html.escape(r.subtitle)}</p>
<div class="kpis">{kpis}</div>
<div class="lead"><p>{html.escape(r.lead)}</p><p class="note">{html.escape(r.lead_note)}</p></div>
<div class="grid">
  <section class="panel"><div class="panel-head"><span class="panel-title">{r.map_name.title()} · where the utility is set from</span>
    <div class="toggles">{toggles}</div></div>
    <div class="mapwrap"><svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="Defensive utility set-ups on {r.map_name.title()}">
      <image href="{href}" x="{x0}" y="{y0}" width="{w}" height="{h}"/>
      <g>{_site_letters(r.map_name)}</g><g>{_callout_labels(r.map_name, box, _marker_positions(r)[1] if r.items else None)}</g><g>{_markers(r)}</g></svg></div></section>
  <section class="panel list"><div class="panel-head"><span class="panel-title">Set-ups by agent</span>
    <span class="sub">Share of the defense rounds in which the agent was played</span></div>{_rows(r)}</section>
</div>
{check}
<h2>How far to trust it</h2><div class="cols">{trust}</div>
<h2>Evidence and method</h2><ul class="evidence">{evidence}</ul>
</main>
<div class="tip" id="tip"></div>
<script type="application/json" id="tipdata">{_tooltip_data(r)}</script>
<script>{JS}</script>
</body></html>"""


# --- report builders ----------------------------------------------------------------------

def _resolve(names: dict[str, str], wanted: str, kind: str) -> str:
    """Name (or id) to id. Two entries can share a name: take the one with the most series, and say so."""
    if wanted in names:
        return wanted
    hits = [k for k, v in names.items() if str(v).lower() == wanted.lower()]
    if not hits:
        raise SystemExit(f"Unknown {kind}: {wanted}")
    if len(hits) > 1:
        counts = utility.series_counts(kind)
        hits.sort(key=lambda k: -counts.get(k, 0))
        print(f"note: {len(hits)} {kind}s named {wanted!r}; using id {hits[0]} (most series). Pass an id to choose.")
    return hits[0]


def _fmt(d: str) -> str:
    return datetime.fromisoformat(d).strftime("%d %b %Y").lstrip("0")


def _span(pr: pd.DataFrame) -> str:
    return f"{_fmt(pr.date.min())} to {_fmt(pr.date.max())}" if len(pr) else "no matches"


def _rounds(pr: pd.DataFrame) -> int:
    return len(pr[["series_id", "game_id", "round"]].drop_duplicates())


def _agents(pr: pd.DataFrame, own: list[Spot]) -> list[dict]:
    names = utility.player_names()
    out = []
    for agent in dict.fromkeys(s.agent for s in own):
        g = pr[pr.agent == agent]
        who = g.player_id.value_counts()
        out.append({"agent": agent, "rounds": _rounds(g), "series": g.series_id.nunique(),
                    "players": " / ".join(str(names.get(p, p)) for p in who.index[:2])})
    return out


def _league(map_name: str, agents: set[str], before: str | None, exclude_team=None, exclude_players=None) -> list[Spot]:
    casts, pr = utility.scope(map_name, before=before, agents=agents,
                              exclude_team=exclude_team, exclude_players=exclude_players)
    return shown(utility.spots(casts, pr)) if len(casts) else []


def _evidence(pr: pd.DataFrame, casts: pd.DataFrame, extra: list[str]) -> list[str]:
    return extra + [
        f"{pr.series_id.nunique()} series, {_rounds(pr)} defense rounds and {len(casts)} placeable-utility casts, {_span(pr)}.",
        f"A set-up groups casts of one ability within {SPOT_RADIUS // 100} m of each other. It is listed when used in at least "
        f"{MIN_SHARE:.0%} of the defense rounds in which that agent was played; at most {PER_AGENT} per agent and layer.",
        "League reference: the same method on every other team's matches with the same agents. A coloured set-up is "
        f"marked League standard when a reference set-up of the same ability lies within {2 * SPOT_RADIUS // 100} m.",
        "Positions are where the ability was cast from: GRID records the caster, not the landing point. "
        "Measured median position error at the moment of an event: under 1 m.",
        "Floor plan drawn from where players stood in these matches; location names from the community callout list. "
        "No game art is used.",
    ]


def _lead(subject: str, map_name: str, items: list[Item]) -> tuple[str, str]:
    mine = [it.spot for it in items if it.layer != "league"]
    if not mine:
        return "No placeable utility set-up reached the threshold.", ""
    # Rank by the lower end of the 95% interval of the share, so 3 of 5 rounds does not outrank 30 of 40.
    top = max(mine, key=lambda s: (evaluate.wilson(s.rounds, s.of_rounds)[0], s.rounds))
    band, frac = top.timing
    lead = (f"{subject} sets {top.agent.title()}'s {top.label} at {top.callout} on {map_name.title()} in "
            f"{top.share:.0%} of defense rounds with that agent ({top.rounds} of {top.of_rounds}), {frac:.0%} of casts "
            f"{PHRASE[band]}.")
    own = [it.spot for it in items if it.layer == "own"]
    if own:
        o = max(own, key=lambda s: (evaluate.wilson(s.rounds, s.of_rounds)[0], s.rounds))
        note = (f"Not a league standard: {o.label} ({o.agent.title()}) at {o.callout}, "
                f"{o.rounds} of {o.of_rounds} rounds. {len(own)} of their {len(mine)} set-ups are their own.")
    else:
        note = f"All {len(mine)} of their set-ups match league standards for these agents."
    return lead, note


def team_report(team: str, map_name: str, before: str | None = None, after: str | None = None,
                period: str = "from their matches on record") -> Report:
    teams = utility.team_names()
    team_id = _resolve(teams, team, "team")
    casts, pr = utility.scope(map_name, team_id=team_id, before=before, after=after)
    own = shown(utility.spots(casts, pr))
    league = _league(map_name, {s.agent for s in own}, before, exclude_team=team_id)
    items = _items(own, league)
    name = teams[team_id]
    lead, note = _lead(name, map_name, items)
    n_own = sum(it.layer == "own" for it in items)
    return Report(
        kicker="Opponent scouting", title=name,
        subtitle=f"{map_name.title()}, defense side. Placeable utility {period}, {_span(pr)}.",
        map_name=map_name, items=items, agents=_agents(pr, own),
        kpis=[(str(_rounds(pr)), "Defense rounds", f"{pr.series_id.nunique()} series"),
              (str(sum(it.layer != 'league' for it in items)), "Set-ups listed", "used in 15%+ of rounds"),
              (str(n_own), "Their own", "not a league standard"),
              (_fmt(pr.date.max()) if len(pr) else "-", "Latest match", "")],
        lead=lead, lead_note=note, trust=_trust(roster=False), evidence=_evidence(pr, casts, []),
    )


def roster_report(players: list[str], map_name: str, before: str, check_team: str | None = None,
                  agents: list[str] | None = None) -> Report:
    pn = utility.player_names()
    ids = [_resolve(pn, p, "player") for p in players]
    casts, pr = utility.scope(map_name, players=ids, before=before)
    own = shown(utility.spots(casts, pr))
    if agents:  # agents seen in their first match: keep the players' set-ups and the standards for those agents
        agents = [a.strip().lower() for a in agents]
        own = [x for x in own if x.agent in agents]
    league = _league(map_name, set(agents) if agents else {x.agent for x in own}, before, exclude_players=ids)
    items = _items(own, league)
    teams = utility.team_names()
    came_from = pr.groupby("team_id").series_id.nunique().sort_values(ascending=False)
    roster = ", ".join(str(pn.get(i, i)) for i in ids)
    lead, note = _lead("This roster", map_name, items)
    n_own = sum(it.layer == "own" for it in items)
    report = Report(
        kicker="New roster scouting", title=roster,
        subtitle=(f"{map_name.title()}, defense side. Built only from each player's history before {_fmt(before)}, "
                  "on their previous teams."
                  + (f" Agents set to {', '.join(x.title() for x in agents)}." if agents else "")),
        map_name=map_name, items=items, agents=_agents(pr, own),
        kpis=[(str(_rounds(pr)), "Defense rounds on record", f"{pr.series_id.nunique()} series"),
              (str(sum(it.layer != 'league' for it in items)), "Set-ups from their history", "used in 15%+ of rounds"),
              (str(n_own), "Their own", "not a league standard"),
              (str(len(came_from)), "Previous teams", ", ".join(str(teams.get(t, t)) for t in came_from.index[:2]))],
        lead=lead, lead_note=note, trust=_trust(roster=True, agents_known=bool(agents)),
        evidence=_evidence(pr, casts, [
            "Built from each player's own history before " + _fmt(before) + ", on these teams: "
            + ", ".join(f"{teams.get(t, t)} ({n} series)" for t, n in came_from.items()) + "."]),
    )
    if check_team:
        team_id = _resolve(teams, check_team, "team")
        a_casts, a_pr = utility.scope(map_name, team_id=team_id, after=before)
        actual_all = utility.spots(a_casts, a_pr, min_rounds=2)
        actual = shown(actual_all)
        mine = [it.spot for it in items if it.layer != "league"]
        ref = [it.spot for it in items if it.layer == "league"]
        found_own = sum(any(_same(a, p) for p in mine) for a in actual)
        found_any = sum(any(_same(a, p) for p in mine + ref) for a in actual)
        played = {s.agent for s in actual}
        p_played = [s for s in mine if s.agent in played]
        used = sum(any(_same(p, a) for a in actual_all) for p in p_played)  # as in the backtest
        name = teams[team_id]
        report.check = {
            "title": f"Checked against what {name} then did",
            "cards": [
                (f"{found_own} of {len(actual)}", "main set-ups were in their history",
                 f"{name} then played {a_pr.series_id.nunique()} series on {map_name.title()} ({_rounds(a_pr)} defense rounds, "
                 f"{_span(a_pr)}) with " + ", ".join(sorted(x.title() for x in played)) + "."),
                (f"{found_any} of {len(actual)}", "with the league reference added",
                 "Main set-ups that appear in this report, coloured or grey (same ability, within 6 m)."),
                (f"{used} of {len(p_played)}", "predicted set-ups were run",
                 "Of the coloured set-ups for the agents they actually played, how many they then used at least twice."),
            ],
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--team")
    ap.add_argument("--players", help="comma-separated player names or ids (roster mode)")
    ap.add_argument("--before", help="only matches before this date (YYYY-MM-DD)")
    ap.add_argument("--after", help="only matches on or after this date (team mode)")
    ap.add_argument("--check-team", help="roster mode: compare with this team's matches after --before")
    ap.add_argument("--agents", help="roster mode: comma-separated agents the roster plays on this map, e.g. from its "
                                     "first match; without it the report covers every agent the players played")
    a = ap.parse_args()
    if a.players:
        before = a.before or date.today().isoformat()
        report = roster_report(a.players.split(","), a.map, before, a.check_team,
                              a.agents.split(",") if a.agents else None)
        stem = f"roster_{a.map}_{before}" + ("_agents" if a.agents else "")
    elif a.team:
        report = team_report(a.team, a.map, a.before, a.after)
        stem = f"{a.team.lower().replace(' ', '_')}_{a.map}"
    else:
        raise SystemExit("Give --team or --players")
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{stem}.html"
    out.write_text(render(report), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
