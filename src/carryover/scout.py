"""Opponent scouting report: placeable utility on defense, drawn on a floor plan made from positions.

Each report shows two layers for the same map and agents:
  their set-ups      what the subject did (colour), split into rare elsewhere and standard set-ups
  league standards   what every other team does with those agents (grey rings), as a reference

Two subjects:
  team mode    a team's matches together     python -m carryover.scout --team "Cloud9 GC" --map lotus
  roster mode  a new roster, from each player's own history on any team
               python -m carryover.scout --players sarie,yunie,gia,leelee,marceline --map lotus --before 2026-07-13

Roster mode with --check-team compares the report with what that team then actually did.
Writes one HTML file (the only outside request is for its web fonts) under cache/reports/ (git-ignored).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import functools
import math
import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import config, evaluate, habits, maps, utility
from .utility import FAMILIES, PHRASE, SPOT_RADIUS, Spot

REPORTS = config.CACHE_DIR / "reports"
# Categorical slots validated on the dark surface #191919, all pairs (colour-vision deficiency included).
FONTS = '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">'
COLORS = {FAMILIES[0]: "#338ced", FAMILIES[1]: "#e76624", FAMILIES[2]: "#00a888"}
FLOOR, FLOOR_EDGE = "#2a2d33", "#3b4048"
MIN_SHARE = 0.15
PER_AGENT = 4  # spots per agent and layer; the report is read agent by agent
SETUP_HABIT = "H4 defense setup utility zone"
MARKER_R = 3.4  # grid units
THIN_SERIES = 3  # fewer series than this on an agent: flagged as thin evidence


# --- selection and comparison -------------------------------------------------------------

def shown(spots: list[Spot]) -> list[Spot]:
    """Spots worth a coach's attention: share above MIN_SHARE, the top PER_AGENT per agent, busiest agent first.
    Spots level with the last one kept are kept too: which of two equal spots is dropped must not depend on the order
    of the rows."""
    keep = [s for s in spots if s.share >= MIN_SHARE]
    per_agent: dict[str, list[Spot]] = {}
    for agent in dict.fromkeys(s.agent for s in keep):
        ranked = sorted([s for s in keep if s.agent == agent], key=lambda s: -s.share)
        per_agent[agent] = [s for s in ranked if s.share >= ranked[:PER_AGENT][-1].share]
    # Busiest agent first, judged on the spots actually kept (a spot dropped by the cap does not count).
    weight = {a: max(s.of_rounds for s in ss) for a, ss in per_agent.items()}
    return [s for agent in sorted(per_agent, key=lambda a: -weight[a]) for s in per_agent[agent]]


def _same(a: Spot, b: Spot) -> bool:
    return a.ability == b.ability and math.hypot(a.x - b.x, a.y - b.y) <= 2 * SPOT_RADIUS


def _same_setup(a: Spot, b: Spot) -> bool:
    """The same set-up: within 6 m, or for a wall within WALL_SAME_M metres and WALL_SAME_DEG degrees of aim."""
    if a.ability != b.ability:
        return False
    if a.ability in utility.WALL_LINES:
        return (a.line_aim is not None and b.line_aim is not None
                and math.hypot(a.x - b.x, a.y - b.y) <= utility.WALL_SAME_M * 100
                and utility.angle_diff(a.line_aim, b.line_aim) <= utility.WALL_SAME_DEG)
    return _same(a, b)


def compare(pred: list[Spot], actual: list[Spot]) -> dict:
    """recall: the team's main spots that the prediction had.
    precision: the prediction's spots, for the agents the team actually played, that the team used."""
    p, a = shown(pred), shown(actual)
    played = {s.agent for s in actual}
    p_played = [s for s in p if s.agent in played]
    return {
        "recall": (sum(any(_same_setup(x, y) for y in p) for x in a), len(a)),
        "precision": (sum(any(_same_setup(x, y) for y in actual) for x in p_played), len(p_played)),
        "agents": sorted(played),
    }


# --- report model -------------------------------------------------------------------------

@dataclass
class Item:
    n: int
    spot: Spot
    layer: str  # "own", "standard" (theirs and a league standard), "league" (league only)
    league_rate: float | None = None
    reference: Spot | None = None
    distance_m: float | None = None
    aim_degrees: float | None = None
    rate_count: int = 0
    rate_total: int = 0
    reason: str = ""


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
    side: str = "defender"
    op: utility.OpProfile | None = None
    op_note: str = ""
    self_scout: bool = False  # the subject is the coach's own team: read as what opponents can see
    lineups: list[utility.Lineup] = field(default_factory=list)
    buy_counts: dict[str, int] = field(default_factory=dict)
    formation: dict | None = None
    site_hits: dict | None = None
    duels: dict | None = None
    pistol: dict | None = None
    coverage: str = ""
    executes: dict | None = None
    post_plant: dict | None = None
    ultimates: dict | None = field(default_factory=lambda: {"rows": [], "missing": []})
    site_calls: dict | None = None  # attack: signals that point to a site, and the attack shapes at 0:20


def _is_own(spot: Spot, standards: list[Spot], rate: float) -> bool:
    return not any(_same_setup(spot, standard) for standard in standards) and rate < utility.OWN_MAX_LEAGUE


def _items(own: list[Spot], league: list[Spot], casts: pd.DataFrame | None = None,
           pr: pd.DataFrame | None = None) -> list[Item]:
    """Number spots agent by agent: their own set-ups first, then theirs that are standard, then league-only."""
    items, n = [], 0
    agents = list(dict.fromkeys([s.agent for s in own] + [s.agent for s in league]))
    for agent in agents:
        mine = [s for s in own if s.agent == agent]
        ref = [s for s in league if s.agent == agent]
        measured = casts is not None and pr is not None
        tagged = []
        for s in mine:
            rate_count, rate_total = utility.league_rate_counts(s, casts, pr) if measured else (0, 0)
            rate = rate_count / rate_total if rate_total else (0.0 if measured else None)
            is_own = (_is_own(s, ref, rate) if rate is not None
                      else not any(_same_setup(s, r) for r in ref))
            layer = "own" if is_own else "standard"
            same_ability = [r for r in ref if r.ability == s.ability]
            matched = [r for r in same_ability if _same_setup(s, r)]
            reference = min(matched, key=lambda r: math.hypot(s.x - r.x, s.y - r.y)) if matched else None
            if layer == "own" and reference is None and same_ability:
                reference = min(same_ability, key=lambda r: math.hypot(s.x - r.x, s.y - r.y))
            distance = (math.hypot(s.x - reference.x, s.y - reference.y) / 100
                        if reference is not None else None)
            degrees = (utility.angle_diff(s.line_aim, reference.line_aim)
                       if reference is not None and s.ability in utility.WALL_LINES
                       and s.line_aim is not None and reference.line_aim is not None else None)
            ref_rate = reference.share if reference is not None else None
            ref_count, ref_total = ((reference.rounds, reference.of_rounds)
                                    if reference is not None else (rate_count, rate_total))
            if layer == "standard" and reference is not None:
                if rate is not None and rate >= utility.OWN_MAX_LEAGUE:
                    use = f"league here {rate:.0%} ({rate_count} of {rate_total} rounds)"
                else:
                    use = (f"league uses it in {ref_rate:.0%} of rounds there ({ref_count} of {ref_total} rounds)"
                           if ref_total else "a league set-up")
                if s.ability in utility.WALL_LINES and degrees is not None and reference.line_aim is not None:
                    direction = math.radians(reference.line_aim)
                    dx, dy = s.x - reference.x, s.y - reference.y
                    line_distance = abs(dx * math.sin(direction) - dy * math.cos(direction)) / 100
                    reason = (f"Standard: its line runs {line_distance:.0f} m from the league's wall at "
                              f"{reference.callout}, aim {_count(round(degrees), 'degree')} apart; {use}")
                else:
                    reason = (f"Standard: {distance:.0f} m from the league's usual {reference.label} at "
                              f"{reference.callout}; {use}")
            elif layer == "standard":
                rate_text = f"{rate:.0%}" if rate is not None else "not measured"
                reason = f"Standard: league here {rate_text} ({rate_count} of {rate_total} rounds)"
            elif reference is not None:
                rate_text = f"{rate:.0%}" if rate is not None else "not measured"
                reason = (f"Their own: the nearest league {reference.label} listed is at {reference.callout}, "
                          f"{distance:.0f} m away; league here {rate_text} ({rate_count} of {rate_total} rounds)")
            else:
                rate_text = f"{rate:.0%}" if rate is not None else "not measured"
                reason = (f"Their own: no league {s.label} listed on this map and side; league here "
                          f"{rate_text} ({rate_count} of {rate_total} rounds)")
            tagged.append((s, layer, rate, reference, distance, degrees, rate_count, rate_total, reason))
        tagged.sort(key=lambda t: (t[1] != "own", -t[0].share))
        tagged += [(r, "league", None, None, None, None, 0, 0, "")
                   for r in ref if not any(_same_setup(r, s) for s in mine)]
        for s, layer, rate, reference, distance, degrees, rate_count, rate_total, reason in tagged:
            n += 1
            items.append(Item(n, s, layer, rate, reference, distance, degrees, rate_count, rate_total, reason))
    return items


def _display_spot(item: Item) -> Spot:
    """Use the matched league callout for the label while retaining the team's own marker coordinates."""
    if item.layer == "standard" and item.reference is not None:
        return replace(item.spot, callout=item.reference.callout, near=item.reference.near)
    return item.spot


def _item_reason(item: Item) -> str:
    if item.reason:
        return item.reason
    rate = _league_rate_phrase(item)
    tail = f"; {rate}" if rate else ""
    if item.layer == "standard" and item.reference is not None:
        distance = item.distance_m or 0
        return f"Standard: {distance:.0f} m from the league's usual {item.reference.label} at {item.reference.callout}{tail}"
    if item.layer == "standard":
        return f"Standard: {rate or 'league rate not measured'}"
    if item.reference is not None:
        distance = item.distance_m or 0
        return (f"Their own: the nearest league {item.reference.label} listed is at {item.reference.callout}, "
                f"{distance:.0f} m away{tail}")
    return f"Their own: no league {item.spot.label} listed on this map and side{tail}"


def _league_rate_phrase(item: Item) -> str:
    if item.league_rate is None:
        return ""
    rate = f"league here {item.league_rate:.0%}"
    return f"{rate} ({item.rate_count} of {item.rate_total} rounds)" if item.rate_total else rate


# Site calls chosen on a team's earlier matches, counted on its later ones: from eval/site_calls.md
# (python -m carryover.calltest). Rerun it and update these figures when the rule or the data changes.
SITE_CALL_TRUST = {
    "position": {"hits": 2063, "rounds": 3598, "base": 0.34, "calls": 372, "beat": 283, "enough": 328},
    "utility": {"hits": 1530, "rounds": 2895, "base": 0.34, "calls": 374, "beat": 164, "enough": 242},
}
SITE_CALL_TEAM_MAPS = 425  # team-maps with 4+ series tested in eval/site_calls.md


def site_call_trust() -> list[tuple[str, str, str]]:
    """The held-out check of the site calls, as (value, title, text), one per kind of call."""
    out = []
    for kind, label in (("position", "position calls"), ("utility", "utility calls")):
        d = SITE_CALL_TRUST[kind]
        out.append((f"{d['hits'] / d['rounds']:.0%}",
                    f"of later rounds followed the site for {label}",
                    f"{d['hits']} of {d['rounds']} later rounds with the signal ended with a plant at the called site, "
                    f"against {d['base']:.0%} of all those teams' later rounds at that site. {d['calls']} calls chosen "
                    f"on the first half of {SITE_CALL_TEAM_MAPS} team-maps, counted on the second half; "
                    f"{d['beat']} of {d['enough']} seen in 5+ later rounds beat that base by 10 points or more."))
    return out


def others_use(side: str, agents_known: bool) -> dict | None:
    """The backtest's control: how often the league's other teams used the same 'their own' spots."""
    from . import backtest

    path = backtest.calls_path(side)
    if not path.exists():
        return None
    return backtest.compare_with_others(pd.read_parquet(path), "agents" if agents_known else "before")


def _others_text(side: str, agents_known: bool) -> str:
    c = others_use(side, agents_known)
    if c is None:
        return ""
    text = f" Other teams then used those same spots {c['others']:.0%} of the time"
    return text + ("." if c["lo"] > 0 else f": on {utility.SIDES[side]} no clear difference was measured.")


def _trust(roster: bool, agents_known: bool = False, side: str = "defender") -> list[tuple[str, str, str]]:
    """Measured trust, from the held-out evaluation and the roster backtest (cache), as (value, title, text).
    Roster mode gets the roster numbers; team mode only what applies to a team that stayed together."""
    out = []
    bt = config.CACHE_DIR / habits.DERIVED / ("report_backtest.parquet" if side == "defender"
                                              else "report_backtest_attack.parquet")
    if bt.exists() and roster:
        d = pd.read_parquet(bt).sum(numeric_only=True)
        teams = int(pd.read_parquet(bt).team_id.nunique())
        if agents_known:
            out.append((f"{d.added_used / d.added_n:.0%}",
                        "of 'their own' calls came true",
                        f"{int(d.added_used)} of {int(d.added_n)} 'their own' set-ups, for the agents of the roster's first "
                        f"match, were used again in its later matches, across the {teams} rosters reshuffled in 2026 that "
                        f"could be tested on {utility.SIDES[side]}." + _others_text(side, True)))
            out.append((f"{d.recall_both / d.main:.0%}",
                        "of a new roster's main set-ups were in its report",
                        f"{int(d.recall_both)} of {int(d.main)} main set-ups, coloured or grey, once their agents were "
                        "known. The rest are new: re-scout after their first matches."))
        else:
            out.append((f"{d.x_own_used / d.x_own_n:.0%}",
                        "of 'their own' calls came true without knowing their agents",
                        f"{int(d.x_own_used)} of {int(d.x_own_n)} across the {teams} rosters reshuffled in 2026 that could be "
                        f"tested on {utility.SIDES[side]}: players "
                        f"often switch agents after a move. Set the agents seen in their first match and this rises to "
                        f"{d.added_used / d.added_n:.0%}." + _others_text(side, False)))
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
    if side != "defender":  # the carry-over of set-up habits was measured on defense only
        if not roster:  # site calls are drawn for a team's own attack rounds
            out.extend(site_call_trust())
        return out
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


OFF_FLOOR = 10  # grid cells: a callout further than this from the drawn floor is not written


@functools.lru_cache(maxsize=None)
def _floor_distance(map_name: str) -> np.ndarray:
    from scipy import ndimage
    return ndimage.distance_transform_edt(~maps.floor_mask(map_name))


def _callout_labels(map_name: str, box, markers: np.ndarray | None = None) -> str:
    """Callout names that touch neither another name nor a marker: moved just above or below when
    needed, skipped when no free place is left. Names far from the drawn floor (an area with too few
    positions on record) are left out rather than written over empty space; names are kept inside the frame."""
    x0, y0, w, h = box
    dist = _floor_distance(map_name)
    placed, out = [], []
    marks = [] if markers is None else [(float(u), float(v)) for u, v in markers]
    for c in sorted(maps.callouts(map_name), key=lambda c: c["name"]):
        if c["region"] == "Site":
            continue
        u, v0 = (float(a) for a in _uv(map_name, c["x"], c["y"]))
        if not (x0 <= u <= x0 + w and y0 <= v0 <= y0 + h):
            continue
        iu, iv = min(max(int(u), 0), maps.GRID - 1), min(max(int(v0), 0), maps.GRID - 1)
        if dist[iv, iu] > OFF_FLOOR:
            continue
        half = len(c["name"]) * 1.05
        u = min(max(u, x0 + half + 0.5), x0 + w - half - 0.5)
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
        arrow = ""
        if s.aim is not None:
            angle = math.radians(s.aim)
            ax, ay = (float(c) for c in _uv(r.map_name, s.x + math.cos(angle) * utility.ARROW_LEN,
                                             s.y + math.sin(angle) * utility.ARROW_LEN))
            ax, ay = ax + u - tu, ay + v - tv  # keep the aim when the marker was moved off a neighbour
            length = math.hypot(ax - u, ay - v)
            if length:
                ex, ey = (ax - u) / length, (ay - v) / length
                sx, sy = u + ex * MARKER_R * 1.15, v + ey * MARKER_R * 1.15
                hx, hy = ax - ex * 3.2, ay - ey * 3.2
                w = 1.6
                arrow = (f'<line class="aimline" x1="{sx:.1f}" y1="{sy:.1f}" '
                         f'x2="{hx - ex * 2:.1f}" y2="{hy - ey * 2:.1f}"/>'
                         f'<path class="aimhead" d="M{hx:.1f} {hy:.1f} L{hx - ex * 2.6 - ey * w:.1f} '
                         f'{hy - ey * 2.6 + ex * w:.1f} L{hx - ex * 2.6 + ey * w:.1f} '
                         f'{hy - ey * 2.6 - ex * w:.1f} Z"/>')
        thin = f' title="thin: {s.series} series"' if s.series < THIN_SERIES else ""
        out.append(f'<g class="spot fam{fam} layer-{it.layer}" style="color:{color}"{thin} {_attrs(it)}>'
                   f'{dots}{lead}{arrow}{body}</g>')
    # Draw league rings first so team markers sit on top.
    out.sort(key=lambda g: "layer-league" not in g)
    return "".join(out)


def _lineup_markers(r: Report) -> str:
    out = []
    for n, lineup in enumerate(r.lineups, 1):
        u, v = (float(c) for c in _uv(r.map_name, lineup.x, lineup.y))
        radians = math.radians(lineup.angle)
        du, dv = math.cos(radians), math.sin(radians)
        tu, tv = (float(c) for c in _uv(r.map_name, lineup.x + du * utility.ARROW_LEN,
                                         lineup.y + dv * utility.ARROW_LEN))
        length = math.hypot(tu - u, tv - v)
        if length == 0:
            continue
        ex, ey = (tu - u) / length, (tv - v) / length
        sx, sy = u + ex * MARKER_R * 1.15, v + ey * MARKER_R * 1.15
        hx, hy = tu - ex * 3.2, tv - ey * 3.2
        w = 1.6
        fam = utility.LINEUP_FAMILIES.index(lineup.family)
        arrow = (f'<line class="lnline" x1="{sx:.1f}" y1="{sy:.1f}" x2="{hx - ex * 2:.1f}" y2="{hy - ey * 2:.1f}"/>'
                 f'<path class="lnhead" d="M{hx:.1f} {hy:.1f} L{hx - ex * 2.6 - ey * w:.1f} {hy - ey * 2.6 + ex * w:.1f} '
                 f'L{hx - ex * 2.6 + ey * w:.1f} {hy - ey * 2.6 - ex * w:.1f} Z"/>')
        out.append(f'<g class="lineup fam{fam}" data-ln="{n}">{arrow}'
                   f'<circle class="lineupdot" cx="{u:.1f}" cy="{v:.1f}" r="{MARKER_R:.1f}"/>'
                   f'<text class="lnlabel" x="{u:.1f}" y="{v + 1.1:.1f}">L{n}</text></g>')
    return "".join(out)


COUNTER = {  # (side the opponent plays, family) -> what the coach's team can do about it; used when an ability has no entry below
    ("defender", "Trap or alarm"): "clear it or send utility through it before the first player commits there.",
    ("defender", "Camera, turret or device"): "break or blind it before the hit, or it reports the push.",
    ("defender", "Wall, smoke or slow"): "plan the entry around it: wait it out, or fake there and hit elsewhere.",
    ("attacker", "Trap or alarm"): "it watches their flank; do not flank through it alone, or clear it before rotating.",
    ("attacker", "Camera, turret or device"): "shoot it early or hold an angle it does not see.",
    ("attacker", "Wall, smoke or slow"): "expect their push behind it; hold for the entry through it or play the retake.",
}

# (side the opponent plays, ability) -> (what to expect, what to do). Written for the coach's team: when the opponent
# defends, the coach's team attacks into the set-up; when the opponent attacks, the coach's team defends against it.
ABILITY_COUNTER = {
    ("defender", "trapwire"): ("a Trapwire", "Shoot its anchor or clear it with utility before the first player crosses: "
                               "whoever trips it is tethered and revealed."),
    ("defender", "spycam"): ("a Spycam", "One bullet breaks it: clear it before anyone shows, or the push is called "
                             "before contact."),
    ("defender", "cyber-cage"): ("a Cyber Cage", "Cypher triggers it as you enter to cut vision: do not walk through it "
                                 "into his crossfire. Wait it out, or show there to draw it and hit elsewhere."),
    ("defender", "alarmbot"): ("an Alarmbot", "Whoever it catches becomes Vulnerable: shoot it from range or clear it "
                               "with utility before the entry."),
    ("defender", "turret"): ("a Turret", "It shoots the first player in its arc and tells Killjoy where the push is: "
                             "destroy it from outside its arc or blind it before the hit."),
    ("defender", "nanoswarm"): ("a hidden Nanoswarm", "Killjoy sets it off to stop the plant or a push through there: "
                                "find and shoot it before planting, or plant away from it."),
    ("defender", "razorvine"): ("a hidden Razorvine", "It is near invisible until Vyse activates it, then slows and "
                                "damages anyone moving through: spot it and shoot it out, or clear the spot with "
                                "utility, before the team commits."),
    ("defender", "shear"): ("a Shear", "Its wall rises behind the first player through and cannot be destroyed: enter in "
                            "pairs, or trip it with one player before the rest commit."),
    ("defender", "trademark"): ("a Trademark", "It slows whoever crosses and warns Chamber, who holds an angle nearby: "
                                "shoot it before crossing. It switches off while Chamber is out of range, so a fake "
                                "that pulls him away opens it."),
    ("defender", "sonic-sensor"): ("a Sonic Sensor", "It concusses on noise: walk past it, or shoot it before running "
                                   "or shooting near it."),
    ("defender", "barrier-mesh"): ("a Barrier Mesh", "It walls the entry off: shoot the centre node to drop every wall "
                                   "(a side node drops only its own), or hit another way while it stands."),
    ("defender", "crosscut"): ("Veto's Crosscut", "He can teleport back to it: expect him to reappear there after "
                               "contact, and check it before planting."),
    ("defender", "chokehold"): ("a Chokehold", "It holds whoever triggers it: find and shoot it before the entry."),
    ("defender", "interceptor"): ("an Interceptor", "It stops thrown utility: destroy it first, or the execute utility "
                                  "is lost."),
    ("defender", "barrier-orb"): ("a Barrier Orb wall", "It delays the push: break a section with damage, or hit "
                                  "another way while it stands."),
    ("defender", "toxic-screen"): ("a Toxic Screen", "Viper raises it to cut the site in two, and crossing it applies "
                                   "Decay: cross together behind your own smokes or flashes, or hit where it does not "
                                   "reach."),
    ("attacker", "trapwire"): ("a Trapwire on their flank", "A flank through there gets called: shoot the "
                               "anchor first, or rotate another way."),
    ("attacker", "spycam"): ("a Spycam", "It gives them a read before they commit: shoot it as soon as it is seen."),
    ("attacker", "cyber-cage"): ("a Cyber Cage", "It covers their hit or the plant: hold an off angle rather than the "
                                 "edge of the smoke, and expect the push through it."),
    ("attacker", "alarmbot"): ("an Alarmbot on their flank", "Shoot it before rotating through, or whoever it catches "
                               "becomes Vulnerable."),
    ("attacker", "turret"): ("a Turret watching their flank or the plant", "Destroy it before rotating or retaking "
                             "through its arc."),
    ("attacker", "nanoswarm"): ("a Nanoswarm for the post-plant", "Expect it on the spike: find it or bait it before "
                                "defusing."),
    ("attacker", "razorvine"): ("a Razorvine for their hit or the post-plant", "Vyse activates it as you retake "
                                "through: spot it and shoot it out first, or retake from another side."),
    ("attacker", "shear"): ("a Shear on their flank", "It cuts a rotation in two: rotate as a pair, or another way."),
    ("attacker", "trademark"): ("a Trademark on their flank", "Shoot it before rotating through, or it slows you and "
                                "warns Chamber. It is off while he is far from it."),
    ("attacker", "sonic-sensor"): ("a Sonic Sensor on their flank", "Rotate past it quietly, or shoot it first."),
    ("attacker", "barrier-mesh"): ("a Barrier Mesh", "It cuts a rotation or guards the plant: shoot the centre node to "
                                   "drop every wall, or retake from another side."),
    ("attacker", "crosscut"): ("Veto's Crosscut", "He can teleport back to it for a fast flank or rotation: watch it "
                               "when he disappears."),
    ("attacker", "chokehold"): ("a Chokehold on their flank or the retake path", "Find and shoot it before going "
                                "through."),
    ("attacker", "interceptor"): ("an Interceptor", "It stops retake utility: destroy it before throwing yours."),
    ("attacker", "barrier-orb"): ("a Barrier Orb wall", "It covers their hit or the plant: expect the plant behind it "
                                  "and retake from the other side."),
    ("attacker", "toxic-screen"): ("a Toxic Screen", "It splits the site for their hit: expect them to cross behind it; "
                                   "hold the gaps or play the retake."),
}
LATE = {  # (side the opponent plays, time band) -> what the timing adds
    ("defender", "20-40 s"): "It goes down mid-round, often after a rotation: a hit before then meets it unset.",
    ("defender", "40 s+"): "It goes down late, for the retake: expect it after the plant.",
    ("attacker", "40 s+"): "It goes down late, for the post-plant: expect it on the retake.",
}


def _counter(s: Spot, side: str, layer: str = "own", rate: float | None = None) -> str:
    """A suggestion for one of their set-ups, from the ability, where it is, when it goes down and the count it
    rests on."""
    band, _ = s.timing
    known = ABILITY_COUNTER.get((side, s.ability))
    if side == "attacker" and (s.ability == "shear" or s.callout.casefold() == "attacker spawn"):
        text = f"It watches the flank at {s.callout}: do not flank through it alone; clear it with utility or two players."
    elif known:
        thing, action = known
        if s.ability in utility.THROWN_PLACED:
            if s.ability == "razorvine" and s.aim is None:
                thing = f"a {s.label} thrown from {s.callout}"
                action = "Where it lands varies, so check the VOD rounds below for the spots."
            else:
                thing = f"a {s.label} {_spot_place_text(s, layer, rate)}"
            text = f"Expect {thing}, set {PHRASE[band]}. {action}"
        else:
            text = f"Expect {thing} at {s.callout}, set {PHRASE[band]}. {action}"
    else:
        action = COUNTER[(side, s.family)]
        text = f"{action[0].upper()}{action[1:]}"
    spawn_flank = side == "attacker" and (s.ability == "shear" or s.callout.casefold() == "attacker spawn")
    if side == "attacker" and s.ability == "toxic-screen" and s.plants and not spawn_flank:
        tell = utility.plant_compare(s.plants, getattr(s, "plants_without", {}) or {})
        if tell is None:
            text = ("Their rounds with it show no clear tell against their rounds without it: "
                    "do not prepare one site from it alone.")
        elif tell["direction"] == "to":
            text = (f"Their rounds with it point to {tell['zone']}: {_tell_counts(tell, planted=True)}; "
                    "prepare for that site.")
        else:
            text = (f"Their rounds with it point away from {tell['zone']}: {_tell_counts(tell)}; "
                    "look for the hit elsewhere.")
    if (side, band) in LATE:
        text += " " + LATE[(side, band)]
    if side == "attacker":
        text = (text.replace("rotations", "flanks").replace("rotation", "flank")
                .replace("rotating", "moving").replace("rotate", "move"))
    return f"{text.rstrip('.')} ({s.rounds} of {s.of_rounds} rounds with {s.agent.title()})."


def _overall_outcome(outcomes: dict[str, list[int]]) -> tuple[int, int, int, int] | None:
    if not outcomes:
        return None
    totals = [sum(values[i] for values in outcomes.values()) for i in range(4)]
    return tuple(totals)


def _spot_place_text(s: Spot, layer: str = "own", rate: float | None = None) -> str:
    if s.ability not in utility.THROWN_PLACED:
        return _side_near(s.near)
    if s.aim is not None and s.toward:
        return f"thrown from {s.callout} toward {s.toward}"
    if s.aim is None:
        if layer == "own":
            league = f" (league here {rate:.0%})" if rate is not None else ""
            return (f"thrown from {s.callout}, a spot other teams rarely throw it from{league}; "
                    "where it lands varies")
        return f"thrown from {s.callout}; where it lands varies"
    if s.aim_spread is not None and s.aim_spread > utility.THROWN_MAX_SPREAD:
        return f"thrown from {s.callout}, in several directions"
    return f"thrown from {s.callout}"


TAG_HELP = {
    "own": (f"Other teams set it here in under {utility.OWN_MAX_LEAGUE:.0%} of their rounds with this agent. "
            f"For Toxic Screen, the same wall means within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees of aim."),
    "standard": (f"Theirs, and within 6 m of one of the league's main set-ups (Toxic Screen: within "
                  f"{utility.WALL_SAME_M} m with aim within {utility.WALL_SAME_DEG} degrees) or used there in "
                  f"{utility.OWN_MAX_LEAGUE:.0%} or more of league rounds. On defense, an established own set-up "
                  "with a consistent aim or a non-thrown ability is preferred over a throw with an inconsistent aim."),
    "league": "A main set-up of other teams playing this agent here, which this team does not use. For comparison.",
}


def _key() -> str:
    """What the three tags mean, above the list."""
    return (f'<div class="key"><span><span class="tag own" title="{TAG_HELP["own"]}">Their own</span> other teams '
            f'set it here in under {utility.OWN_MAX_LEAGUE:.0%} of their rounds: prepare for it</span>'
            f'<span><span class="tag std" title="{TAG_HELP["standard"]}">Standard</span> {TAG_HELP["standard"]}</span>'
            f'<span><span class="tag ref" title="{TAG_HELP["league"]}">League</span> usual elsewhere, not used by them'
            '</span><span>Rounds won with and without it: a correlation, not a cause. Rounds without it include rounds '
            'where the player set up elsewhere.</span></div>')


def _share_bar(s: Spot, layer: str) -> str:
    cls = "" if layer == "league" else f' class="f{FAMILIES.index(s.family)}"'
    return (f'<div class="bar"><span{cls} style="width:{min(s.share, 1) * 100:.0f}%"></span></div>'
            f'<div class="frac"><b>{s.share:.0%}</b> <span>{s.rounds}/{s.of_rounds}</span></div>')


def _outcome_text(values: list[int] | tuple[int, ...]) -> str:
    won, count, won_without, without = values
    if count > 0 and without == 0:
        return "used in every round: nothing to compare"
    if without < utility.OUTCOME_MIN:
        return "too few rounds without it to compare"
    if count < utility.OUTCOME_MIN:
        return "too few rounds with it to compare"
    return (f"won {won} of {count} with it ({won / count:.0%}) · "
            f"{won_without} of {without} without ({won_without / without:.0%})")


def _tell_counts(tell: dict, planted: bool = False) -> str:
    (k_with, n_with), (k_without, n_without) = tell["with"], tell["without"]
    lead = "planted there in " if planted else ""
    return f"{lead}{k_with} of {n_with} with it, {k_without} of {n_without} without"


def _tell_text(counts: dict[str, int], without: dict[str, int] | None) -> str:
    """Compare the plant sites of rounds with a set-up against the agent's rounds without it."""
    tell = utility.plant_compare(counts, without or {})
    if tell is None:
        return "no clear tell"
    if tell["direction"] == "to":
        return f"points to {tell['zone']}: {_tell_counts(tell, planted=True)}"
    return f"points away from {tell['zone']}: {_tell_counts(tell)}"


def _plant_line(counts: dict[str, int], without: dict[str, int] | None = None) -> str:
    if not counts:
        return ""
    zones = sorted(((zone, count) for zone, count in counts.items() if zone != "no plant"),
                   key=lambda row: (-row[1], row[0]))
    parts = [f"planted {name} {count}" for name, count in zones]
    if counts.get("no plant"):
        parts.append(f"no plant {counts['no plant']}")
    return "Rounds with it: " + ", ".join(parts) + " · " + _tell_text(counts, without)


def _outcome_html(outcomes: dict[str, list[int]]) -> str:
    values = _overall_outcome(outcomes)
    return f'<div class="outcome">{_outcome_text(values)}</div>' if values is not None else ""


def _thin_badge(count: int, unit: str) -> str:
    return (f' <span class="thin" title="thin: {count} {unit}">thin: {count} {unit}</span>'
            if count < THIN_SERIES else "")


def _attrs(it: Item) -> str:
    """What the filters read: set-up number, agent, ability and (for their set-ups) the players."""
    s = it.spot
    players = "" if it.layer == "league" else "|".join(s.players)
    extra = (f' data-patch="{html.escape(json.dumps(s.by_patch, separators=(",", ":")))}"'
             f' data-buy="{html.escape(json.dumps(s.by_buy, separators=(",", ":")))}"'
             f' data-context="{html.escape(json.dumps(s.by_context, separators=(",", ":")))}"'
             f' data-out="{html.escape(json.dumps(s.outcome if it.layer != "league" else {}, separators=(",", ":")))}"')
    if it.layer != "league":
        extra += f' data-comp="{html.escape(json.dumps(s.by_comp, separators=(",", ":")))}"'
    return (f'data-tag="{it.n}" data-n="{it.n}" data-agent="{s.agent}" data-ability="{s.ability}" data-layer="{it.layer}" '
            f'data-fam="{FAMILIES.index(s.family)}" data-out-min="{utility.OUTCOME_MIN}" '
            f'data-players="{html.escape(players)}"{extra}')


def _vod_text(v: dict) -> str:
    return (f"{_fmt(v['date'])}, map {v['map_no']} vs {v['vs']}: round{'s' if len(v['rounds']) > 1 else ''} "
            + ", ".join(str(x) for x in v["rounds"]))


def _vod_html(s: Spot) -> str:
    if not s.vod:
        return ""
    items = "".join(f"<li>{html.escape(_vod_text(v))}</li>" for v in s.vod)
    return (f'<details class="vod noprint"><summary>Rounds to check on VOD</summary><ul>{items}</ul>'
            f'<p class="sub">The latest {len(s.vod)} {"game" if len(s.vod) == 1 else "games"} with it; round numbers as in the match.</p></details>')


def _lineup_vod_html(lineup: utility.Lineup) -> str:
    if not lineup.vod:
        return ""
    items = "".join(f"<li>{html.escape(_vod_text(v))}</li>" for v in lineup.vod)
    return (f'<details class="vod noprint"><summary>Rounds to check on VOD</summary><ul>{items}</ul>'
            f'<p class="sub">The latest {len(lineup.vod)} {"game" if len(lineup.vod) == 1 else "games"} with it; '
            "round numbers as in the match.</p></details>")


def _lineup_time(seconds: float) -> str:
    if abs(seconds) <= 2:
        return "at the round start"
    n = int(round(abs(seconds)))
    duration = f"{n} s" if abs(seconds) < 60 else utility.clock(n)
    return f"{duration} before the round starts" if seconds < 0 else f"{duration} into the round"


def _named(players) -> list[str]:
    """Player names that exist: the official list leaves a few players without one."""
    return [p for p in players if isinstance(p, str) and p]


def _lineup_suffixes(lineups: list[utility.Lineup], map_name: str) -> list[str]:
    """Disambiguate repeated lineup descriptions by locating later cast spots from the first."""
    out = [""] * len(lineups)
    positions = [tuple(float(c) for c in _uv(map_name, ln.x, ln.y)) for ln in lineups]
    for i, lineup in enumerate(lineups):
        identity = (lineup.ability, tuple(_named(lineup.players)), lineup.callout, lineup.toward)
        for j, earlier in enumerate(lineups[:i]):
            if identity != (earlier.ability, tuple(_named(earlier.players)), earlier.callout, earlier.toward):
                continue
            dx, dy = positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]
            distance = int(round(math.hypot(lineup.x - earlier.x, lineup.y - earlier.y) / 100))
            if distance:
                sectors = ("east", "south-east", "south", "south-west", "west", "north-west", "north", "north-east")
                direction = sectors[int((math.degrees(math.atan2(dy, dx)) + 22.5) // 45) % 8]
                out[i] = f" · {distance} m {direction} of L{j + 1}"
            break
    return out


def _side_near(near: str) -> str:
    first, separator, second = near.partition(", toward ")
    return f"{first}, {second} side" if separator else near


def _lineup_rows(r: Report) -> str:
    out = []
    word = utility.SIDES[r.side]
    suffixes = _lineup_suffixes(r.lineups, r.map_name)
    for n, lineup in enumerate(r.lineups, 1):
        fam = utility.LINEUP_FAMILIES.index(lineup.family)
        toward = f", toward {html.escape(lineup.toward)}" if lineup.toward else ""
        thin = _thin_badge(lineup.series, "series")
        attributes = (f'data-tag="L{n}" data-patch="{html.escape(json.dumps(lineup.by_patch, separators=(",", ":")))}" '
                      f'data-buy="{html.escape(json.dumps(lineup.by_buy, separators=(",", ":")))}" '
                      f'data-context="{html.escape(json.dumps(lineup.by_context, separators=(",", ":")))}" '
                      f'data-out="{html.escape(json.dumps(lineup.outcome, separators=(",", ":")))}" '
                      f'data-out-min="{utility.OUTCOME_MIN}" '
                      f'data-players="{html.escape("|".join(_named(lineup.players)))}"')
        named = _named(lineup.players)
        players = " · " + " / ".join(html.escape(p) for p in named) if named else ""
        plant = (f'<div class="plant-line">'
                 f'{html.escape(_plant_line(lineup.plants, getattr(lineup, "plants_without", {})))}</div>'
                 if r.side == "attacker" and lineup.plants else "")
        out.append(
            f'<div class="lineup-row fam{fam}" data-ln="{n}" data-agent="{html.escape(lineup.agent)}" '
            f'data-ability="{html.escape(lineup.ability)}" {attributes}><span class="lnnum">L{n}</span>'
            f'<div class="what"><div class="ab">{html.escape(lineup.label)}'
            f' <span class="tag lineup-tag">Lineup</span>{thin}</div>'
            f'<div class="sub">{html.escape(lineup.agent.title())}{players} · from '
            f'{html.escape(lineup.callout)}{toward}{suffixes[n - 1]}</div></div>'
            f'<div class="share"><div class="bar"><span class="lf{fam}" '
            f'style="width:{min(lineup.share, 1) * 100:.0f}%"></span></div>'
            f'<div class="frac"><b>{lineup.share:.0%}</b> <span>{lineup.rounds}/{lineup.of_rounds}</span></div></div>'
            f'<div class="when"><div>Median {_lineup_time(lineup.t_med)}</div>'
            f'<div class="sub">{lineup.series} series · {word} side</div></div>'
            f'{_outcome_html(lineup.outcome)}'
            f'{plant}'
            f'{_lineup_vod_html(lineup)}</div>'
        )
    return "".join(out)


def _rotation_moves(moves: list[dict], rounds: int = 0) -> str:
    """The most frequent site changes; moves are counted per player, so they can outnumber the rounds."""
    if not moves:
        return "no site-to-site changes were sampled"
    parts = [f'{move["from"]} to {move["to"]} ({move["count"]} moves)' for move in moves]
    more = sum(move["count"] for move in moves) > rounds > 0
    return "most often " + ", ".join(parts) + (", as several players can move in one round" if more else "")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _retake_result_text(site: dict) -> str:
    """Retakes won out of the plants with a defender still alive, and how many plants were left out."""
    plants, left_out = site.get("retake_plants", site["plants"]), site.get("left_out", 0)
    if not plants:
        return f"no defender was alive at the {_count(left_out, 'plant')}"
    left = f"; {_count(left_out, 'plant')} with no defender alive left out" if left_out else ""
    return f"won {site['won']} of {plants} ({site['won'] / plants:.0%}{left})"


def _stack_text(stacked: dict, total: int) -> str:
    rounds = int(stacked.get("rounds", 0))
    share = rounds / total if total else 0
    by_site = stacked.get("by_site", {})
    sites = sorted(by_site.items(), key=lambda row: (-row[1], row[0]))
    detail = ": " + ", ".join(f"{site} {count}" for site, count in sites) if sites else ""
    return (f"{utility.FORMATION_STACK}+ defenders on one site in {rounds} of {total} "
            f"({share:.0%}){detail}")


def _lineups(r: Report, href: str, box) -> str:
    head = ('<h2>Lineups: the throws they repeat</h2>'
            '<p class="lineup-explain">GRID records where a throw starts and where the player looks, not where it lands: '
            'each arrow shows the spot and the direction, not the landing point.</p>')
    if not r.lineups:
        return head + '<p class="plain">No repeated lineups met the three-round minimum and 25% share threshold.</p>'

    x0, y0, w, h = box
    marks = np.array([[float(c) for c in _uv(r.map_name, ln.x, ln.y)] for ln in r.lineups])
    families = "".join(
        f'<span><i class="ldot lf{i}"></i>{html.escape(family)}</span>'
        for i, family in enumerate(utility.LINEUP_FAMILIES)
        if any(ln.family == family for ln in r.lineups)
    )
    return f'''{head}
<div class="grid solo lineup-grid">
  <section class="screen"><div class="cap"><b>{r.map_name.title()}, repeated throws from here</b>
    <span class="capr"><span>Cast spot and aim direction</span><button class="fs noprint" type="button" hidden aria-label="Show the map and the list full screen">Full screen</button></span></div>
    <div class="mapwrap"><svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="Lineup cast spots and aim directions on {r.map_name.title()}">
      <image href="{href}" x="{x0}" y="{y0}" width="{w}" height="{h}"/>
      <g>{_site_letters(r.map_name)}</g><g>{_callout_labels(r.map_name, box, marks)}</g><g>{_lineup_markers(r)}</g></svg></div></section>
  <section class="list"><div class="listhead"><b>Repeated lineups</b>
    <span>Share of {utility.SIDES[r.side]} rounds with that agent</span></div>
    <div class="lineup-key">{families}</div>{_lineup_rows(r)}</section>
</div>'''


def _formation_section(r: Report) -> str:
    if r.side != "defender":
        return ""  # formations describe the defense; an attack report shows where they hit instead
    timestamp = f"0:{utility.FORMATION_T:02d}"
    head = f'<section class="formations"><h2 id="formations">Where the five stand at {timestamp}</h2>'
    head += ('<p class="plain formation-note">A player counts for a site when the callout carries its letter: '
             'A Main and A Link count for A.</p>')
    if r.kicker.startswith("New roster"):
        return head + '<p class="plain">Formations need matches together: shown once the roster has played.</p></section>'
    formation = r.formation or {"total": 0, "top": [], "stacked": {"rounds": 0, "won": 0, "total": 0}}
    rotations = formation.get("rotations", {"rounds": 0, "total": formation["total"], "moves": []})
    rotation_text = (f'A defender changed site between 0:{utility.FORMATION_T:02d} and 0:{utility.ROTATION_T:02d} '
                     f'in {rotations["rounds"]} of {rotations["total"]} rounds; '
                     f'{_rotation_moves(rotations["moves"], rotations["rounds"])}.')
    head += f'<p class="plain rotation-note" data-tag="F6">{html.escape(rotation_text)}</p>'
    total = formation["total"]
    if not total or not formation["top"]:
        return head + f'<p class="plain">No formation samples were available within {utility.FORMATION_WINDOW} seconds of {timestamp} in {total} defense rounds.</p></section>'
    rows = []
    for row in formation["top"]:
        rows.append(
            f'<div class="formation-row" data-tag="F{len(rows) + 1}"><b>{html.escape(row["formation"])}</b>'
            f'<div class="tacticbar"><i style="width:{row["share"] * 100:.0f}%"></i></div>'
            f'<span>{row["rounds"]} of {total} rounds ({row["share"]:.0%}) · won {row["won"]} of {row["rounds"]}</span></div>')
    stacked = formation["stacked"]
    rows.append(f'<p class="plain stacked" data-tag="F5">Stacked: {_stack_text(stacked, total)} · '
                f'won {stacked["won"]} of {stacked["rounds"]}.</p>')
    return head + '<div class="formation-list">' + "".join(rows) + '</div></section>'


def _afterplant_text(data: dict) -> str:
    total, measured, missing = data["plants"], data["measured"], data["missing"]
    when = f"{utility.POSTPLANT_T} s after a plant at {data['zone']}"
    if not measured:
        return f"{when}: no positions recorded (0 of {total} plants)."
    over = f"; the other {missing} ended sooner" if missing else ""
    callouts = ", ".join(f"{row['name']} in {row['rounds']}" for row in data.get("callouts", []))
    nobody = f"; nobody alive in {data['nobody']}" if data.get("nobody") else ""
    return (f"{when} ({measured} of {total} rounds{over}): {data['mean_alive']:.1f} attackers alive on average"
            + nobody + (f"; at least one at {callouts} of {measured}." if callouts else "."))


def _retake_setup_text(data: dict) -> str:
    total, measured, missing = data["plants"], data["measured"], data["missing"]
    if not measured:
        return f"Retake set-up: no positions recorded (0 of {total} plants)."
    lost = f"; {missing} without positions" if missing else ""
    others = ", ".join(f"{'elsewhere' if row['zone'] == 'other' else 'in the ' + row['zone'] + ' area'} in {row['rounds']}"
                       for row in data.get("others", []))
    return (f"Retake set-up ({measured} of {total} plants{lost}): {data['mean_alive']:.1f} defenders alive on average "
            f"at the plant; at least one already in the {data['zone']} area in {data['on_site']} of {measured}"
            + (f"; at least one {others} of {measured}." if others else "."))


def _position_map_alt(data: dict, side: str) -> str:
    callouts, measured, total = data.get("callouts", []), data.get("measured", 0), data.get("plants", 0)
    who = (f"attacker {utility.POSTPLANT_T} s after their plant" if side == "attacker"
           else "defender when the opponents planted")
    head = f"Rounds with at least one living {who}, by callout, in {measured} of {total} planted rounds: "
    if not callouts:
        return head + f"no callout was held in {utility.PP_MAP_MIN_ROUNDS} or more."
    return head + "; ".join(
        f"{row['name']} {row['rounds']} (" + ", ".join(f"{n} on {'other' if site == 'other' else site} plants"
                                                         for site, n in row["by_site"].items()) + ")"
        for row in callouts) + "."


def _site_hits_section(r: Report) -> str:
    if r.site_hits is None:
        return ""
    data = r.site_hits
    total = data["total"]
    head = '<section class="sitehits"><h2 id="sitehits">Where they hit</h2>'
    if not total:
        return head + '<p class="plain">No attack rounds in this report.</p></section>'
    rows = []
    for i, site in enumerate(data["sites"], 1):
        name = "Other" if site["zone"] == "other" else site["zone"]
        win_rate = site["won"] / site["plants"] if site["plants"] else 0
        buy_data = html.escape(json.dumps(site.get("by_buy", {}), separators=(",", ":")))
        post = next((row for row in (r.post_plant or {}).get("sites", []) if row["zone"] == site["zone"]), None)
        post_line = ""
        after_line = ""
        if post is not None:
            high_n, low_n = post["alive_high"]["rounds"], post["alive_low"]["rounds"]
            alive_text = (f"with {post['alive_threshold']}+ alive: {post['alive_high']['won']} of {high_n}; "
                          f"with {post['alive_threshold'] - 1} or fewer: {post['alive_low']['won']} of {low_n}")
            post_line = (f'<span class="post-plant">Won after the plant {html.escape(alive_text)}; '
                         f'{html.escape(_league_after_plant(post["league"]))}.</span>')
            after = site.get("after", post.get("after"))
            if after is not None:
                after_line = (f'<span class="afterplant" data-tag="A{i}">[A{i}] '
                              f'{html.escape(_afterplant_text(after))}</span>')
        rows.append(f'<div class="sitehit-row" data-tag="H{i}" data-zone="{html.escape(site["zone"])}" data-sitebuy="{buy_data}">'
                    f'<b>[H{i}] {html.escape(name)}</b>'
                    f'<span class="site-count">{site["plants"]} of {total} attack rounds with a plant here ({site["share"]:.0%})</span>'
                    f'<span class="site-result">Median {utility.clock(site["t_med"])} after the buy phase across {_count(site["plants"], "plant")} · '
                    f'won {site["won"]} of {site["plants"]} ({win_rate:.0%})</span>{post_line}{after_line}</div>')
    without = data["without"]
    share = without["rounds"] / total
    no_plant_rate = without["won"] / without["rounds"] if without["rounds"] else 0
    buy_data = html.escape(json.dumps(without.get("by_buy", {}), separators=(",", ":")))
    rows.append(f'<div class="sitehit-row" data-tag="H0" data-zone="no plant" data-sitebuy="{buy_data}"><b>[H0] No plant</b>'
                f'<span class="site-count">{without["rounds"]} of {total} attack rounds ({share:.0%})</span>'
                f'<span class="site-result">Won {without["won"]} of {without["rounds"]} rounds ({no_plant_rate:.0%})</span></div>')
    return (head + '<p class="plain">Plant times are seconds after the buy phase ends.</p>'
            + '<div class="sitehit-list">' + "".join(rows) + '</div></section>')


def _league_after_plant(result: dict) -> str:
    if not result.get("total"):
        return "no league figure for this site (0 of 0 plants)"
    return f"league {result['share']:.0%} won after a plant here ({result['won']} of {result['total']})"


def _league_result_text(result: dict) -> str:
    if not result.get("total"):
        return "no league comparison (0 of 0 rounds)"
    return f"league {result['share']:.0%} ({result['won']} of {result['total']})"


def _defuse_text(site: dict) -> str:
    """Defuses only when they differ from the wins: after a plant, defenders win by defusing."""
    if site["defuses"] == site["won"]:
        return ", each by a defuse" if site["won"] else ""
    return f", {site['defuses']} by defuse"


def _rate_relation(value: float, reference: float) -> str:
    shown, league = round(value * 100), round(reference * 100)
    return "above" if shown > league else "below" if shown < league else "level with"


SITE_CLASS = {"A": "site-a", "B": "site-b", "C": "site-c", "no plant": "site-none"}


def _signal_label(c: dict, short: bool = False) -> str:
    """4+ attackers at C at 0:20, or Fade's Prowler from C in the first 25 s."""
    if c["kind"] == "position":
        return f"{c['count']}+{'' if short else ' attackers'} at {c['zone']} at 0:{int(c['t']):02d}"
    return (f"{c['agent'].title()}'s {_ability_text(c['ability'])} from {c['zone']} "
            f"in the first {utility.SIGNAL_CAST_WINDOW} s")


def _plant_order(plants: dict[str, int], first: str | None = None) -> list[tuple[str, int]]:
    """Plant zones by count (the called site first), no plant last."""
    zones = sorted(((z, n) for z, n in plants.items() if z != "no plant" and z != first and n),
                   key=lambda row: (-row[1], row[0]))
    head = [(first, plants.get(first, 0))] if first else []
    tail = [("no plant", plants["no plant"])] if plants.get("no plant") else []
    return head + zones + tail


def _call_text(c: dict, total: int) -> str:
    site, n, k = c["zone"], c["rounds"], c["k"]
    others = [f"{zone} in {count}" if zone != "no plant" else f"no plant in {count}"
              for zone, count in _plant_order(c["plants"], site)[1:]]
    league = c["league"]
    league_text = (f"league {league['share']:.0%} ({league['k']} of {league['n']})" if league["n"]
                   else "league: no rounds to compare (0 of 0)")
    return (f"{_signal_label(c)}: {site} plant in {k} of {n} rounds ({k / n:.0%})"
            + (", " + ", ".join(others) if others else "")
            + f"; {league_text}; all their rounds {c['base_share']:.0%} ({c['base_k']} of {total}). "
            f"Expect about {c['expected']:.0%} in a new match.")


def _against_text(a: dict) -> str:
    rest = a["plants"].get("no plant", 0)
    return (f"{_signal_label(a, short=True)}: {a['zone']} plant in {a['k']} of {a['rounds']} rounds "
            f"({a['k'] / a['rounds']:.0%})" + (f", no plant in {rest}" if rest else "") + ". Seen often, but too weak to call the site.")


def _shape_text(row: dict, total: int) -> str:
    after = ", ".join(f"{zone} {count}" for zone, count in _plant_order(row.get("plants", {})))
    return (f"{row['formation']}: {row['rounds']} of {total} attack rounds ({row['share']:.0%})"
            + (f" · then {after}" if after else "") + f" · won {row['won']} of {row['rounds']}")


def _call_bar(plants: dict[str, int], first: str, league: float | None) -> str:
    """Stacked bar of the rounds with a signal by what followed, with a tick at the league share."""
    n = sum(plants.values())
    if not n:
        return ""
    segments = "".join(f'<i class="{SITE_CLASS.get(zone, "site-other")}" style="width:{count / n * 100:.1f}%"></i>'
                       for zone, count in _plant_order(plants, first))
    label = ", ".join(f"{zone} {count}" for zone, count in _plant_order(plants, first)) + f" of {n} rounds"
    tick = ""
    if league is not None:
        tick = f'<span class="calltick" style="left:{min(max(league, 0), 1) * 100:.1f}%"></span>'
        label += f"; league {league:.0%}"
    return f'<div class="callbar" role="img" aria-label="{html.escape(label)}">{segments}{tick}</div>'


def _site_calls_section(r: Report) -> str:
    data = getattr(r, "site_calls", None)
    if r.side != "attacker" or r.kicker.startswith("New roster"):
        return ""
    data = data or {}  # a report saved before site calls existed still gets the section, saying nothing was measured
    total = data.get("total", 0)
    intro = ("What an opponent can read from our rounds before the plant. " if r.self_scout else "")
    head = ('<section class="sitecalls"><h2 id="sitecalls">What follows: signals and the site</h2>'
            f'<p class="plain">{intro}Given a signal, which site followed, over all {total} attack rounds, no-plant rounds '
            f'included. Positions at 0:10, 0:20 and 0:30 (a sample less than {utility.SIGNAL_SAMPLE_GAP} s before the '
            f'plant is left out); utility cast from a zone in the first {utility.SIGNAL_CAST_WINDOW} s, at least '
            f'{utility.SIGNAL_CAST_GAP} s before the plant. A call needs {utility.CALL_MIN_ROUNDS}+ rounds, its site '
            f'in {utility.CALL_MIN_SHARE:.0%}+ of them and {utility.CALL_MIN_LIFT * 100:.0f} points above all their rounds; '
            f'"expect" weighs the league as {utility.CALL_PRIOR} rounds. These are patterns, not causes.</p>')
    if not total:
        return head + '<p class="plain">No attack rounds in this report.</p></section>'
    legend = ('<p class="pplegend calllegend"><span><i class="ppdot site-a"></i>A plant</span>'
              '<span><i class="ppdot site-b"></i>B plant</span><span><i class="ppdot site-c"></i>C plant</span>'
              '<span><i class="ppdot site-none"></i>No plant</span><span><i class="tickdot"></i>League share for the '
              'same signal</span></p>')
    rows = []
    for n, call in enumerate(data.get("calls", []), 1):
        rows.append(f'<div class="call-row" data-tag="C{n}"><b>[C{n}]</b>'
                    f'{_call_bar(call["plants"], call["zone"], call["league"]["share"] if call["league"]["n"] else None)}'
                    f'<span>{html.escape(_call_text(call, total))}</span></div>')
    for site in data.get("no_call", []):
        rows.append(f'<p class="plain nocall">No signal points to {html.escape(site["zone"])}: '
                    f'{_count(site["plants"], "plant")}.</p>')
    against = data.get("against")
    if against:
        rows.append(f'<div class="call-row against"><b>Not a call</b>{_call_bar(against["plants"], against["zone"], None)}'
                    f'<span>{html.escape(_against_text(against))}</span></div>')
    shapes = data.get("shapes") or {}
    shape_rows = []
    for i, row in enumerate(shapes.get("top", []), 1):
        shape_rows.append(f'<div class="call-row shape-row" data-tag="S{i}"><b>[S{i}] {html.escape(row["formation"])}</b>'
                          f'{_call_bar(row.get("plants", {}), None, None)}'
                          f'<span>{html.escape(_shape_text(row, shapes.get("total", total)))}</span></div>')
    shape_html = (f'<h3>Attack shapes at 0:{utility.SIGNAL_TIMES[1]:02d}</h3><p class="plain">Where the five stand at '
                  f'0:{utility.SIGNAL_TIMES[1]:02d}, read like the defense formations; a player counts for a site when the '
                  'callout carries its letter.</p>' + "".join(shape_rows)) if shape_rows else ""
    return head + legend + '<div class="call-list">' + "".join(rows) + shape_html + '</div></section>'


def _site_call_facts(r: Report) -> list[str]:
    """The site-call section for the assistant, in the page's wording."""
    data = getattr(r, "site_calls", None)
    if r.side != "attacker" or r.kicker.startswith("New roster") or not data or not data.get("total"):
        return []
    total = data["total"]
    lines = [f"Site signals: given a signal, which site followed, over all {total} attack rounds, no-plant rounds "
             "included; patterns, not causes."]
    lines += [f"[C{n}] {_call_text(call, total)}" for n, call in enumerate(data.get("calls", []), 1)]
    lines += [f"No signal points to {site['zone']}: {_count(site['plants'], 'plant')}." for site in data.get("no_call", [])]
    if data.get("against"):
        lines.append("Not a call: " + _against_text(data["against"]))
    shapes = data.get("shapes") or {}
    lines += [f"[S{i}] Attack shape at 0:{utility.SIGNAL_TIMES[1]:02d} {_shape_text(row, shapes.get('total', total))}."
              for i, row in enumerate(shapes.get("top", []), 1)]
    return lines


def _executes_section(r: Report) -> str:
    if r.side != "attacker" or r.kicker.startswith("New roster"):
        return ""
    data = r.executes or {"sites": [], "too_few": []}
    pieces = ['<section class="executes"><h2 id="executes">How they hit each site</h2>'
              '<p class="plain">Full buys and forces, 25 s before each plant; the Buy filter does not apply here. '
              'Casts show where the caster stood, not where the utility landed.</p>']
    for site in data.get("too_few", []):
        pieces.append(f'<p class="plain execute-small">{html.escape(site["zone"])}: {_count(site["plants"], "plant")}, '
                      'too few to read an execute.</p>')
    for n, site in enumerate(data.get("sites", []), 1):
        pairs = []
        for pair in site.get("pairs", []):
            league = pair["league"]
            league_text = (f"league {league['share']:.0%}, {league['count']} of {league['total']}"
                           if league["total"] else "no league figure, 0 of 0")
            pairs.append(f'{pair["agent"].title()} {_ability_text(pair["ability"])} from '
                         f'{pair["callout"]} {pair["count"]} of {site["plants"]}, '
                         f'{utility.clock(pair["median_before"])} before the plant ({league_text})')
        required = math.ceil(utility.EXEC_MIN_SHARE * site["plants"])
        rows = ("; ".join(pairs) if pairs else
                f"No ability pair reached {required} of {site['plants']} plants ({utility.EXEC_MIN_SHARE:.0%}).")
        pieces.append(f'<div class="execute-site" data-tag="E{n}"><h3>{html.escape(site["zone"])} · '
                      f'{site["plants"]} plants on full buys and forces</h3><p>[E{n}] {html.escape(rows)}'
                      f'{"" if rows.endswith(".") else "."}</p></div>')
    if not data.get("sites") and not data.get("too_few"):
        pieces.append('<p class="plain">No full-buy or force plants were recorded.</p>')
    return "".join(pieces) + "</section>"


def _retakes_section(r: Report) -> str:
    if r.side != "defender":
        return ""
    data = r.post_plant or {"sites": [], "no_plant": {"rounds": 0, "won": 0}}
    pieces = ['<section class="retakes"><h2 id="retakes">Retakes by site</h2>']
    if r.kicker.startswith("New roster"):
        pieces.append('<p class="plain roster-retakes-note">With their previous teams, not together.</p>')
    for n, site in enumerate(data.get("sites", []), 1):
        total = site["total_rounds"]
        share = site["plants"] / total if total else 0
        retake_plants = site.get("retake_plants", site["plants"])
        rate = site["won"] / retake_plants if retake_plants else 0
        league = site["league"]
        league_text = _league_result_text(league)
        high, low = site["alive_high"], site["alive_low"]
        high_name = f"{site['alive_threshold']}+ alive"
        low_name = f"{site['alive_threshold'] - 1} or fewer alive"
        relation = _rate_relation(rate, league["share"]) if league["total"] else "compared with"
        league_pct = f"{league['share']:.0%} ({league['won']} of {league['total']})" if league["total"] else "no league figure (0 of 0)"
        retake_possessive = "Our" if r.self_scout else "Their"
        call = (f"{retake_possessive} {site['zone']} retake: no plant with a defender still alive." if not retake_plants else
                f"{retake_possessive} {site['zone']} retake: {site['won']} of {retake_plants}, {relation} the league's "
                f"{league['share']:.0%}." if league["total"] else
                f"{retake_possessive} {site['zone']} retake: {site['won']} of {retake_plants}, no league figure.")
        defuse = _defuse_text(site)
        row_text = (f"{site['zone']} · opponents planted in {site['plants']} of {total} defense rounds "
                    f"({share:.0%}); {_retake_result_text(site)}{defuse}; "
                    f"median plant time {utility.clock(site['t_med'])}; {league_text}. "
                    f"With {high_name} at the plant: won {high['won']} of {high['rounds']}; "
                    f"with {low_name}: won {low['won']} of {low['rounds']}. ")
        if site.get("retake_setup") is not None:
            row_text += _retake_setup_text(site["retake_setup"])
        pieces.append(f'<div class="retake-row" data-tag="R{n}"><b>[R{n}] {html.escape(row_text)}</b>'
                      f'<span class="retake-call">{html.escape(call)}</span></div>')
    no_plant = data.get("no_plant", {"rounds": 0, "won": 0})
    pieces.append(f'<p class="plain" data-tag="R0">No plant: won {no_plant["won"]} of {no_plant["rounds"]}.</p>')
    return "".join(pieces) + "</section>"


def _separate(spots: list[dict]) -> None:
    """Move overlapping markers apart, in place, so that no count hides another."""
    for _ in range(40):
        moved = False
        for i, a in enumerate(spots):
            for b in spots[i + 1:]:
                du, dv = b["u"] - a["u"], b["v"] - a["v"]
                gap, need = math.hypot(du, dv), a["r"] + b["r"] + 0.6
                if gap >= need - 0.01:
                    continue
                du, dv = (du / gap, dv / gap) if gap else (1.0, 0.0)
                push = (need - gap) / 2
                a["u"], a["v"] = a["u"] - du * push, a["v"] - dv * push
                b["u"], b["v"] = b["u"] + du * push, b["v"] + dv * push
                moved = True
        if not moved:
            return


def _pp_map(r: Report, href: str, box, kind: str) -> str:
    attacking = kind in ("attack", "attacker")
    if attacking and r.kicker.startswith("New roster"):
        return ""
    data = (r.post_plant or {}).get("position_map", {})
    callouts = data.get("callouts", [])
    x0, y0, w, h = box
    coords = {str(c["name"]): c for c in maps.callouts(r.map_name)}
    site_order = {"A": 0, "B": 1, "C": 2, "Mid": 3, "other": 4}
    spots = []
    for row in callouts:
        point = coords.get(str(row["name"]))
        if point is None:
            continue
        u, v = (float(value) for value in _uv(r.map_name, point["x"], point["y"]))
        by_site = row.get("by_site", {})
        site = min(by_site, key=lambda value: (-by_site[value], site_order.get(value, 9), value)) if by_site else "other"
        spots.append({"name": str(row["name"]), "rounds": int(row["rounds"]), "site": site, "u": u, "v": v,
                      "r": min(3 + math.sqrt(max(row["rounds"], 0)) * 0.7, 9.0),
                      "is_site": point.get("region") == "Site"})
    _separate(spots)
    labels = _callout_labels(r.map_name, box, [(spot["u"], spot["v"]) for spot in spots])
    markers = []
    for spot in spots:
        # A marker whose name found no free place among the callout labels carries it: sites below, others above.
        label = html.escape(spot["name"].upper())
        y = spot["v"] + spot["r"] + 3 if spot["is_site"] else spot["v"] - spot["r"] - 1
        name = "" if f">{label}</text>" in labels else f'<text class="co" x="{spot["u"]:.1f}" y="{y:.1f}">{label}</text>'
        markers.append(
            f'<g class="ppm site-{html.escape(spot["site"].casefold())}" data-callout="{html.escape(spot["name"])}" '
            f'data-rounds="{spot["rounds"]}"><circle cx="{spot["u"]:.1f}" cy="{spot["v"]:.1f}" r="{spot["r"]:.1f}"/>'
            f'<text class="ppnum" x="{spot["u"]:.1f}" y="{spot["v"] + 1:.1f}">{spot["rounds"]}</text>{name}</g>')
    word = f"{utility.POSTPLANT_T} s after the plant" if attacking else "at the plant"
    who = "attacker" if attacking else "defender"
    # At the plant the event itself carries every position; 10 s later the last one seen is used.
    age = ", from the last position seen before that moment, which can be several seconds old" if attacking else ""
    title = (f"{r.map_name.title()}, where they sit after the plant" if attacking else
             f"{r.map_name.title()}, where the retake starts")
    legend = "".join(f'<span><i class="ppdot site-{site.casefold()}"></i>{site} plant</span>'
                      for site in ("A", "B", "C") if any(row.get("by_site", {}).get(site) for row in callouts))
    if any(row.get("by_site", {}).get("other", 0) for row in callouts):
        legend += '<span><i class="ppdot site-other"></i>Other plant site</span>'
    alternative = _position_map_alt(data, r.side)
    return (f'<section class="plant-position-map"><h2>{html.escape(title)}</h2>'
            f'<p class="plain">The number on a marker is the rounds with at least one living {who} at that callout '
            f'{html.escape(word)}{age}. The colour is the site planted '
            f'most often in those rounds.</p>'
            f'<div class="grid solo ppgrid"><div class="screen"><div class="cap"><b>{html.escape(title)}</b>'
            '<span class="capr"><button class="fs noprint" type="button" hidden '
            'aria-label="Show the map full screen">Full screen</button></span></div>'
            f'<div class="mapwrap"><svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="{html.escape(title)}">'
            f'<image href="{html.escape(href)}" x="{x0}" y="{y0}" width="{w}" height="{h}"/>'
            f'<g>{_site_letters(r.map_name)}</g><g>{labels}</g>'
            f'<g>{"".join(markers)}</g></svg></div></div></div>'
            f'<div class="pplegend" aria-label="Plant site colours">{legend}</div>'
            f'<details class="ppalt"><summary>Counts behind the map</summary>{html.escape(alternative)}</details></section>')


def _ultimate_time(seconds: float) -> str:
    return "before the round" if seconds < 0 else utility.clock(seconds)


def _ability_text(ability: str) -> str:
    words = ability.replace("-", " ").title().replace("'S", "'s").split(" ")
    return " ".join(w.lower() if i and w in ("The", "Of", "A", "An") else w for i, w in enumerate(words))


def _ultimates_section(r: Report) -> str:
    data = r.ultimates or {"rows": [], "missing": []}
    intro = "From their history. " if r.kicker.startswith("New roster") else ""
    if r.self_scout:
        intro = "What opponents can see in our rounds. "
    left_out = data.get("buy_phase", 0)
    note = (f" {left_out} ultimate record{'s' if left_out != 1 else ''} stamped in the buy phase "
            f"{'are' if left_out != 1 else 'is'} left out: that time is not the real cast." if left_out else "")
    pieces = [f'<section class="ultimates"><h2 id="ultimates">Ultimates</h2><p class="plain">{intro}'
              f'Round counts are for the player on that agent.{note}</p>']
    for n, row in enumerate(data.get("rows", []), 1):
        word = utility.SIDES[r.side]
        zones = ", ".join(f"{zone}: {count} of {row['rounds']}" for zone, count in row["zones"].items()) or "no measured cast zones"
        plant_word = "our plant" if r.self_scout else "their plant"
        after = (f"{row['after_plant']} of {row['rounds']} after {plant_word}" if r.side == "attacker" else
                 f"{row['after_plant']} of {row['rounds']} after the plant, during the retake")
        text = (f"{row['player']} · {_ability_text(row['ability'])}: {row['rounds']} of {row['of_rounds']} {word} rounds "
                f"({row['share']:.0%}), median {_ultimate_time(row['t_med'])}; {zones}; {after}.")
        pieces.append(f'<div class="ultimate-row" data-tag="U{n}">[U{n}] {html.escape(text)}</div>')
    for missing in data.get("missing", []):
        pieces.append(f'<p class="plain ultimate-missing">{html.escape(missing["agent"].title())}\'s ultimate is not recorded in this data '
                      f'({html.escape(missing["player"])}).</p>')
    if not data.get("rows") and not data.get("missing"):
        pieces.append('<p class="plain">No ultimate casts were recorded for players on this side.</p>')
    return "".join(pieces) + "</section>"


def _duel_bands(bands: dict[str, list[int]]) -> str:
    parts = []
    for label, (count, total) in bands.items():
        parts.append(f"{count} of {total} in {label} ({count / total:.0%})" if total else f"0 of 0 in {label}")
    return " · ".join(parts)


def _first_duels_section(r: Report) -> str:
    if r.kicker.startswith("New roster"):
        return ""
    data = r.duels or {"players": [], "left_out": 0, "league": {}}
    players = []
    facts = []
    for n, player in enumerate(data.get("players", []), 1):
        wins, losses = player["kill_round_wins"], player["death_round_wins"]
        kill_calls = ", ".join(player["kill_calls"]) or "not named"
        death_calls = ", ".join(player["death_calls"]) or "not named"
        lines = (f"won {player['won_duels']} of {player['duels']} first duels · median {utility.clock(player['t_med'])}; "
                 f"first kills at {kill_calls}; first deaths at {death_calls}; "
                 f"{'we' if r.self_scout else 'they'} won {wins} of {player['kill_rounds']} rounds after taking the first kill"
                 + (f" ({wins / player['kill_rounds']:.0%})" if player["kill_rounds"] else "")
                 + f" and {losses} of {player['death_rounds']} after losing it"
                 + (f" ({losses / player['death_rounds']:.0%})" if player["death_rounds"] else "") + ".")
        players.append(f'<div class="duel-row" data-tag="D{n}"><b>[D{n}] {html.escape(player["name"])}</b><span>{html.escape(lines)}</span>'
                       f'<span class="sub">First-kill times: {html.escape(_duel_bands(player["kill_bands"]))}; '
                       f'first-death times: {html.escape(_duel_bands(player["death_bands"]))}</span></div>')
        facts.append(f"[D{n}] {player['name']}: {lines} First-kill timing { _duel_bands(player['kill_bands']) }; "
                     f"first-death timing {_duel_bands(player['death_bands'])}.")
    league = data.get("league", {})
    league_text = "; ".join(f"{name}: {count} of {total} first kills ({count / total:.0%})" if total else
                             f"{name}: 0 of 0 first kills" for name, (count, total) in league.items())
    left = data.get("left_out", 0)
    return (f'<section class="firstduels"><h2 id="firstduels">First duels</h2>'
            f'<p class="plain">Median time and the two most frequent positions are shown for each player. '
            f'{left} players with fewer than {utility.OPENING_MIN} first duels left out. '
            f'Other teams first-kill timing: {html.escape(league_text) or "no league first kills recorded"}.</p>'
            + ("".join(players) if players else '<p class="plain">No players reached the first-duel minimum.</p>')
            + '</section>')


def _first_duels_facts(r: Report) -> list[str]:
    data = r.duels or {}
    facts = []
    for n, player in enumerate(data.get("players", []), 1):
        kills, deaths = player["kill_rounds"], player["death_rounds"]
        kill_result = f"{'we' if r.self_scout else 'they'} won {player['kill_round_wins']} of {kills} rounds after taking the first kill"
        death_result = f"{'we' if r.self_scout else 'they'} won {player['death_round_wins']} of {deaths} rounds after losing it"
        facts.append(f"[D{n}] {player['name']}: {player['won_duels']} of {player['duels']} first duels; "
                     f"median {utility.clock(player['t_med'])}; first kills at {', '.join(player['kill_calls']) or 'not named'}; "
                     f"first deaths at {', '.join(player['death_calls']) or 'not named'}; {kill_result}; {death_result}. "
                     f"First-kill time: {_duel_bands(player['kill_bands'])}; "
                     f"first-death time: {_duel_bands(player['death_bands'])}.")
    return facts


def _pistol_text(result: dict, status: str) -> str:
    summary = result.get(status, {"rounds": 0, "buys": {}})
    labels = {"full": "full buys", "force": "forced", "eco": "ecos", "pistol": "pistols",
              "unclassified": "unclassified"}

    def buys_text(round_summary: dict, second: bool = False) -> str:
        # In round 2 the pistol winners keep weapons and shields: a high loadout is not a full buy yet.
        names = {**labels, "full": f"loadout worth {utility.BUY_FULL:,}+"} if second else labels
        parts = [f"{names.get(buy, buy)} in {count} of {round_summary['rounds']} (won {won})"
                 for buy, (count, won) in round_summary.get("buys", {}).items()]
        return "; ".join(parts) or "none recorded"

    if "next_rounds" in summary:
        next_rounds = summary["next_rounds"]
        return (f"Round 2 after a {status[6:]} pistol: "
                f"{buys_text(next_rounds.get('2', {'rounds': 0, 'buys': {}}), second=True)}; "
                f"round 3: {buys_text(next_rounds.get('3', {'rounds': 0, 'buys': {}}))}")
    parts = [f"{labels.get(buy, buy)} in {count} of {summary['rounds']} next rounds and won {won} of {count}"
             for buy, (count, won) in summary.get("buys", {}).items()]
    return "; ".join(parts) or f"no next rounds recorded after a {status[6:]} pistol"


def _pistol_status_text(result: dict, status: str) -> str:
    text = _pistol_text(result, status)
    return text if "next_rounds" in result.get(status, {}) else f"After a {status[6:]} pistol: {text}"


def _pistol_plant_text(data: dict) -> tuple[str, str]:
    total = int(data.get("rounds", 0))
    plants = data.get("plants", {})
    order = {"A": 0, "B": 1, "C": 2, "Mid": 3, "other": 4, "no plant": 5}
    zones = sorted(plants.items(), key=lambda row: (order.get(row[0], 6), row[0]))
    counts = ", ".join(f"{zone}: {count} of {total}" for zone, count in zones) or "no plants recorded"
    sites = {zone: count for zone, count in plants.items() if zone != "no plant" and count > 0}
    highest = max(sites.values(), default=0)
    if not highest or sites.get("other") == highest:
        return counts, ""  # nothing to name: no plant, or a zone whose site is unknown leads
    leaders = sorted(zone for zone, count in sites.items() if count == highest)
    names = (f"{', '.join(leaders[:-1])} and {leaders[-1]}" if len(leaders) > 1 else leaders[0])
    each = " each" if len(leaders) > 1 else ""
    return counts, f"planted most often at {names} ({highest} of {total}{each})"


def _pistol_formation_text(data: dict) -> str:
    total = int(data.get("rounds", 0))
    repeated = {name: count for name, count in data.get("formations", {}).items() if count >= 2}
    if repeated:
        rest = total - sum(repeated.values())
        text = (f"Pistol formations at 0:{utility.FORMATION_T:02d}: "
                + ", ".join(f"{name} in {count} of {total}" for name, count in repeated.items()))
        return text + (f"; the other {rest} did not repeat." if rest > 0 else ".")
    sites = data.get("most_sites", {})
    ranked = sorted((name for name in ("A", "B", "C") if sites.get(name)), key=lambda name: (-sites[name], name))
    parts = [f"on {name} in {sites[name]} of {total} pistol rounds" if i == 0 else f"on {name} in {sites[name]}"
             for i, name in enumerate(ranked)]
    if sites.get("tied"):
        parts.append(f"tied in {sites['tied']} of {total}")
    return "No formation repeated; most defenders " + (", ".join(parts) or "had no site samples") + "."


def _pistol_section(r: Report) -> str:
    if r.kicker.startswith("New roster"):
        return ""
    data = r.pistol or {"rounds": 0, "won": 0, "plants": {}, "formations": {}, "most_sites": {},
                        "after_won": {"rounds": 0, "buys": {}}, "after_lost": {"rounds": 0, "buys": {}}}
    total, won = data["rounds"], data["won"]
    pieces = [f'<section class="pistols"><h2 id="pistols">Pistol and the two rounds after</h2>'
              f'<p class="plain">Won {won} of {total} pistol rounds on this side.</p>']
    if r.side == "attacker":
        plants, top = _pistol_plant_text(data)
        top_text = f"; {top}" if top else ""
        pieces.append(f'<p data-tag="P1">Attack pistol plant zones: {html.escape(plants)}{html.escape(top_text)}.</p>')
        facts = f"[P1] Attack pistols: won {won} of {total}; plant zones {plants}{top_text}."
    else:
        forms = _pistol_formation_text(data)
        pieces.append(f'<p data-tag="P1">{html.escape(forms)}</p>')
        facts = f"[P1] Defense pistols: won {won} of {total}; {forms}"
    after_won = _pistol_status_text(data, "after_won")
    after_lost = _pistol_status_text(data, "after_lost")
    pieces.append(f'<p data-tag="P2">{html.escape(after_won)}. {html.escape(after_lost)}.</p></section>')
    return "".join(pieces)


def _attack_lead(subject: str, map_name: str, data: dict, self_scout: bool = False) -> tuple[str, str]:
    sites = data.get("sites", []) if data else []
    total = int(data.get("total", 0)) if data else 0
    no_plant = int(data.get("without", {}).get("rounds", total)) if data else 0
    if not sites:
        lead = (f"Opponents can see that we planted in 0 of {total} attack rounds on {map_name.title()}. No plant in {total}."
                if self_scout else f"{subject} planted in 0 of {total} attack rounds on {map_name.title()}. No plant in {total}.")
    else:
        top = max(sites, key=lambda row: row["plants"])
        rest = [site for site in sites if site is not top]
        others = [f"{site['zone']} in {site['plants']}" for site in rest]
        suffix = (" and ".join(others) if len(others) == 2 else
                  ", ".join(others[:-1]) + f" and {others[-1]}" if len(others) > 2 else
                  others[0] if others else "")
        median = f" {top['zone']} plants come at a median {utility.clock(top['t_med'])}." if top["plants"] else ""
        no_plant_text = f"; no plant in {no_plant}" if no_plant else ""
        starter = "Opponents can see that we plant" if self_scout else f"{subject} plant"
        lead = (f"{starter} {top['zone']} in {top['plants']} of {total} attack rounds on {map_name.title()} "
                f"({top['share']:.0%})" + (f", {suffix}" if suffix else "") + no_plant_text + "." + median)
    return lead, ""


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
            meta = (f"{a['rounds']} {utility.SIDES[r.side]} rounds · {a['series']} series" if a.get("rounds")
                    else "no rounds on record")
            thin = (' <span class="thin">Thin evidence</span>'
                    if a.get("rounds") and a["series"] < THIN_SERIES else "")
            out.append(f'<div class="agent" data-agent="{s.agent}"><span class="agent-name">{html.escape(s.agent.title())}{thin}</span>'
                       f'<span class="agent-meta">{html.escape(who)}{" · " if who else ""}{meta}</span></div>')
        band, frac = s.timing
        own_help = (f"Other teams set it within 6 m in {it.league_rate:.0%} of their rounds with this agent"
                    if it.league_rate is not None else TAG_HELP["own"])
        tag = {"own": f'<span class="tag own" title="{html.escape(own_help)}">Their own</span>',
               "standard": f'<span class="tag std" title="{TAG_HELP["standard"]}">Standard</span>',
               "league": f'<span class="tag ref" title="{TAG_HELP["league"]}">League</span>'}[it.layer]
        who = "" if it.layer == "league" else " · " + " / ".join(s.players)
        league_here = ""  # the reason line under the place carries the league rate
        display_spot = _display_spot(it)
        location = _spot_place_text(display_spot, it.layer)
        thin = _thin_badge(s.series, "series")
        num = (f'<span class="num ringed">{it.n}</span>' if it.layer == "league"
               else f'<span class="num f{FAMILIES.index(s.family)}">{it.n}</span>')
        counter = (f'<div class="counter"><b>{"What an opponent may try" if r.self_scout else "Counter idea"}:</b> '
                   f'{html.escape(_counter(_display_spot(it), r.side, it.layer, it.league_rate))}</div>'
                   if it.layer != "league" else "")
        reason = (f'<div class="reason">{html.escape(_item_reason(it))}</div>' if it.layer != "league" else "")
        plant = (f'<div class="plant-line">{html.escape(_plant_line(s.plants, getattr(s, "plants_without", {})))}</div>'
                 if r.side == "attacker" and it.layer != "league" and s.plants else "")
        out.append(
            f'<div class="row fam{FAMILIES.index(s.family)} layer-{it.layer}" {_attrs(it)}>'
            f'{num}<div class="what"><div class="ab">{html.escape(s.label)} {tag}{thin}</div>'
            f'<div class="sub"><span class="loc">{html.escape(location)}</span>{html.escape(who)}{league_here}</div>{reason}'
            f'{_outcome_html(s.outcome) if it.layer != "league" else ""}{plant}</div>'
            f'<div class="share">{_share_bar(s, it.layer)}</div>'
            f'<div class="when"><div>{html.escape(band)}</div><div class="sub">{frac:.0%} · {s.series} series</div></div>'
            f"{counter}{'' if it.layer == 'league' else _vod_html(s)}</div>"
        )
    return "".join(out)


def _tooltip_data(r: Report) -> str:
    data = {}
    for it in r.items:
        s = it.spot
        band, frac = s.timing
        data[it.n] = {
            "t": f"{it.n}. {s.label} · {s.agent.title()}",
            "l": _spot_place_text(_display_spot(it), it.layer, it.league_rate),
            "s": f"{s.rounds} of {s.of_rounds} {utility.SIDES[r.side]} rounds ({s.share:.0%})"
                + (f" · thin: {s.series} series" if s.series < THIN_SERIES else ""),
            "w": f"{frac:.0%} of casts {band}",
            "p": "League reference, all other teams" if it.layer == "league" else "By " + " / ".join(s.players),
        }
    return json.dumps(data).replace("<", "\\u003c")  # a name must not be able to close the script element


def _filters(r: Report) -> str:
    mine = [it.spot for it in r.items if it.layer != "league"]
    players = sorted({p for s in mine for p in s.players} | {p for ln in r.lineups for p in ln.players}, key=str.lower)
    agents = list(dict.fromkeys([it.spot.agent for it in r.items] + [ln.agent for ln in r.lineups]))
    abilities = list(dict.fromkeys(
        [(it.spot.ability, it.spot.label, it.spot.agent) for it in r.items]
        + [(ln.ability, ln.label, ln.agent) for ln in r.lineups]))

    def select(name: str, label: str, opts: list[tuple[str, str]]) -> str:
        o = "".join(f'<option value="{html.escape(v)}">{html.escape(t)}</option>' for v, t in opts)
        return (f'<label class="fsel"><span>{label}</span><select data-f="{name}">'
                f'<option value="">All</option>{o}</select></label>')

    types = "".join(
        f'<label class="toggle"><input type="checkbox" checked data-fam="{i}">'
        f'<span class="dot f{i}"></span>{html.escape(f)}</label>'
        for i, f in enumerate(FAMILIES) if any(it.spot.family == f for it in r.items)
    ) + ('<label class="toggle"><input type="checkbox" checked data-league="1">'
         '<span class="dot ring"></span>League reference</label>')
    comps: dict[str, int] = {}
    patches: dict[str, int] = {}
    buys: dict[str, int] = {}
    for sp in mine:
        for k, (_, d) in sp.by_comp.items():
            comps[k] = max(comps.get(k, 0), d)
        for k, (_, d) in sp.by_patch.items():
            patches[k] = max(patches.get(k, 0), d)
        for k, (_, d) in sp.by_buy.items():
            buys[k] = max(buys.get(k, 0), d)
    for lineup in r.lineups:
        for k, (_, d) in lineup.by_patch.items():
            patches[k] = max(patches.get(k, 0), d)
        for k, (_, d) in lineup.by_buy.items():
            buys[k] = max(buys.get(k, 0), d)
    roster = r.kicker.startswith("New roster")  # players came from different teams: no shared composition
    comp_sel = (select("comp", "Composition", [(k, ", ".join(a.title() for a in k.split("|"))) for k in
                                                sorted(comps, key=lambda k: -comps[k])])
                if len(comps) > 1 and not roster else "")
    patch_sel = (select("patch", "Patch", [(k, k) for k in sorted(patches, key=lambda v: [int(x) for x in v.split(".") if x.isdigit()])])
                 if len(patches) > 1 else "")
    buy_labels = {"full": "Full buy", "force": "Force", "eco": "Eco", "pistol": "Pistol"}
    for kind, count in r.buy_counts.items():
        buys[kind] = max(buys.get(kind, 0), count)
    if r.site_hits:
        for kind, group in r.site_hits.get("by_buy", {}).items():
            buys[kind] = max(buys.get(kind, 0), int(group.get("total", 0)))
    buy_sel = (select("buy", "Buy", [(k, buy_labels[k]) for k in utility.BUY_TYPES])
               if buys else "")
    return (f'<div class="filters" id="filters">'
            f'{select("player", "Player", [(p, p) for p in players])}'
            f'{select("agent", "Agent", [(a, a.title()) for a in agents])}'
            f'{select("ability", "Ability", [(a, f"{l} ({g.title()})") for a, l, g in abilities])}{comp_sel}{patch_sel}{buy_sel}'
            f'<div class="toggles">{types}</div>'
            f'<span class="fcount" id="fcount"></span><button type="button" class="reset" id="freset">Reset</button></div>')


def _op_positions(r: Report) -> np.ndarray:
    return np.array([[float(c) for c in _uv(r.map_name, a.x, a.y)] for a in r.op.angles])


def _bands_text(bands: dict[str, float], kills: int | None = None) -> str:
    """'63% in 0-20 s · 25% in 20-40 s · 12% after 40 s' from a band dict; empty if there is none."""
    if not bands:
        return ""
    if kills is not None and kills < utility.OP_PCT_KILLS:
        return " · ".join(_band_parts(bands, kills))
    words = {"0-20 s": "in 0-20 s", "20-40 s": "in 20-40 s", "40 s+": "after 40 s"}
    return " \u00b7 ".join(f"{v:.0%} {words.get(k, k)}" for k, v in bands.items())


def _band_parts(bands: dict[str, float], kills: int) -> list[str]:
    if not bands:
        return []
    count_words = {"0-20 s": "in the first 20 s", "20-40 s": "between 20 and 40 s", "40 s+": "after 40 s"}
    if kills < utility.OP_PCT_KILLS:
        return [f"{int(round(frac * kills))} of {kills} kills {count_words.get(name, name)}"
                for name, frac in bands.items()]
    return [f"{frac:.0%} in {name}" if name != "40 s+" else f"{frac:.0%} after 40 s"
            for name, frac in bands.items()]


def _bands_div(bands: dict[str, float], kills: int) -> str:
    if not bands:
        return ""
    parts = (f'<span class="bandpart">{html.escape(part)}</span>' for part in _band_parts(bands, kills))
    return f'<div class="sub bands">{" · ".join(parts)}</div>'


def _op_reference(op: utility.OpProfile, side: str) -> str:
    shares = op.team_shares
    if not shares:
        return f"No other team had at least {utility.OP_TEAM_MIN_ROUNDS} {utility.SIDES[side]} rounds here."
    median = float(np.median(shares))
    top = op.holders[0]["op_rounds"] / op.holders[0]["rounds"] if op.holders and op.holders[0]["rounds"] else 0.0
    sentence = (f"Other teams' main Operator player holds it in a median {median:.0%} of {utility.SIDES[side]} rounds here "
                f"across {len(shares)} teams")
    if top < utility.OP_REF_MIN_SHARE:
        return sentence + "."
    threshold = int(math.floor(top * 100 + 1e-9))
    count = sum(share > 0 and share * 100 >= threshold for share in shares)
    return sentence + f"; {count} of {len(shares)} teams have one at {threshold}% or more."


def _op_full_buy_text(holder: dict) -> str:
    full_rounds = int(holder.get("full_rounds", 0))
    if not full_rounds:
        return ""
    full_op_rounds = int(holder.get("full_op_rounds", 0))
    return f"{full_op_rounds} of {full_rounds} full buys ({full_op_rounds / full_rounds:.0%})"


def op_lead(op: utility.OpProfile | None, side: str = "defender") -> str:
    """The Operator finding in one sentence, the way a coach would say it."""
    if op is None:
        return ""
    reference = _op_reference(op, side)
    if not op.holders:
        return reference if op.team_shares else ""
    hd = op.holders[0]
    s = f"{hd['name']} holds the Operator in {hd['op_rounds']} of {hd['rounds']} rounds ({hd['op_rounds'] / hd['rounds']:.0%})"
    full_buys = _op_full_buy_text(hd)
    if full_buys:
        s += ", " + full_buys
    b = hd.get("bands") or {}
    if hd["kills"] >= utility.OP_MIN_KILLS and b:
        if hd["kills"] < utility.OP_PCT_KILLS:
            parts = _band_parts(b, hd["kills"])
            s += "; " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        else:
            s += (f"; {b.get('0-20 s', 0):.0%} of the kills come in the first 20 s of the round, "
                  f"{b.get('20-40 s', 0):.0%} between 20 and 40 s and {b.get('40 s+', 0):.0%} after 40 s")
    mine = [a for a in op.angles if hd["name"] in a.players and a.kills >= utility.OP_LEAD_KILLS]
    if mine:
        a = mine[0]
        s += f". Most repeated angle: {_angle_name(a)}, {a.kills} kills in {a.rounds} rounds"
    return s + ". " + reference


def _angle_name(a: utility.OpAngle) -> str:
    return f"{a.frm}, inside" if a.frm == a.to else f"{a.frm} \u2192 {a.to}"


def _op_markers(r: Report) -> str:
    """One arrow per angle, from the shooter's named location to the victims'. Named locations only: no recorded
    position is drawn."""
    out = []
    for k, a in enumerate(r.op.angles, 1):
        u, v = (float(c) for c in _uv(r.map_name, a.x, a.y))
        tu, tv = (float(c) for c in _uv(r.map_name, a.vx, a.vy))
        arrow = ""
        length = math.hypot(tu - u, tv - v)
        if length > 2 * MARKER_R:
            ex, ey = (tu - u) / length, (tv - v) / length
            sx, sy = u + ex * MARKER_R * 1.3, v + ey * MARKER_R * 1.3
            hx, hy = tu - ex * 3.2, tv - ey * 3.2  # stop short of the name written at the victims' location
            w = 1.6
            arrow = (f'<line class="opline" x1="{sx:.1f}" y1="{sy:.1f}" x2="{hx - ex * 2:.1f}" y2="{hy - ey * 2:.1f}"/>'
                     f'<path class="ophead" d="M{hx:.1f} {hy:.1f} L{hx - ex * 2.6 - ey * w:.1f} {hy - ey * 2.6 + ex * w:.1f} '
                     f'L{hx - ex * 2.6 + ey * w:.1f} {hy - ey * 2.6 - ex * w:.1f} Z"/>')
        d = MARKER_R * 1.15
        out.append(f'<g class="opspot">{arrow}<path class="opmark" d="M{u:.1f} {v - d:.1f} L{u + d:.1f} {v:.1f} '
                   f'L{u:.1f} {v + d:.1f} L{u - d:.1f} {v:.1f} Z"/>'
                   f'<text class="opnum" x="{u:.1f}" y="{v + 1.2:.1f}">O{k}</text></g>')
    return "".join(out)


OP_ANGLE_NOTE = (f"Only angles that repeat are listed (at least {utility.OP_ANGLE_KILLS} kills in 2 or more rounds, four "
                 "angles at most): the player totals also count kills from other angles.")


def _operator(r: Report, href: str, box) -> str:
    op = r.op
    if op is None:
        return ""
    word = utility.SIDES[r.side]
    lead = op_lead(op, r.side)
    head = ('<section class="operator">' + f'<h2 id="operator" data-tag="Op">Operator on {word}</h2>'
            + (f'<p class="oplead">{html.escape(lead)}</p>' if lead else "")
            + (f'<p class="opnote">{html.escape(r.op_note)}</p>' if r.op_note else ""))
    if not op.holders:
        return (head + f'<p class="plain">No player held an Operator at the end of the buy phase in more than one of '
                f'these {op.rounds} {word} rounds.'
                + ("" if op.team_shares else f' {html.escape(_op_reference(op, r.side))}') + '</p></section>')
    x0, y0, w, h = box

    def holder(hd: dict) -> str:
        n = hd["kills"]
        opening = hd.get("opening", 0)
        t_med = hd.get("t_med", float("nan"))
        bands = _bands_div(hd.get("bands") or {}, n) if n >= utility.OP_MIN_KILLS else ""
        full_buys = _op_full_buy_text(hd)
        round_share = f"{hd['op_rounds'] / hd['rounds']:.0%} of their {word} rounds"
        share_text = round_share + (f" · {full_buys}" if full_buys else "")
        when = (f'<div>{n} {"kill" if n == 1 else "kills"} \u00b7 {opening} opening</div>'
                f'<div class="sub">median {utility.clock(t_med)} into the round</div>'
                + bands if n and t_med == t_med
                else '<div>No kills</div><div class="sub">with the Operator</div>')
        return (f'<div class="oprow"><div class="what"><div class="ab">{html.escape(hd["name"])}</div>'
                f'<div class="sub">{html.escape(", ".join(a.title() for a in hd["agents"]))}</div></div>'
                f'<div class="share"><div class="bar"><span style="width:{hd["op_rounds"] / hd["rounds"] * 100:.0f}%;'
                f'"></span></div><div class="frac"><b>{hd["op_rounds"] / hd["rounds"]:.0%}</b> '
                f'<span>{hd["op_rounds"]} of {hd["rounds"]}</span></div>'
                f'<div class="sub">{html.escape(share_text)}</div>'
                f'</div><div class="when">{when}</div></div>')

    holders = "".join(holder(hd) for hd in op.holders)
    angles = "".join(
        f'<div class="oprow spot-row" data-tag="O{k}"><span class="opn">O{k}</span>'
        f'<div class="what"><div class="ab">{html.escape(_angle_name(a))}'
        f'{_thin_badge(a.rounds, "rounds")}</div>'
        f'<div class="sub">{html.escape(" / ".join(a.players))}</div></div>'
        f'<div class="when"><div>{a.kills} kills \u00b7 {a.rounds} rounds</div><div class="sub">'
        f'{a.opening} opening \u00b7 median {utility.clock(a.t_med)}</div>'
        f'{_bands_div(a.bands, a.kills)}</div></div>'
        for k, a in enumerate(op.angles, 1)) or (
        f'<p class="sub empty-f">No angle repeats often enough to list (at least {utility.OP_ANGLE_KILLS} kills from one '
        'place into another, in 2 or more rounds).</p>')
    if op.angles:
        angles += f'<p class="sub empty-f">{html.escape(OP_ANGLE_NOTE)}</p>'
    league = (f"Other teams: {op.league_opening:.0%} of Operator kills open the round"
              if op.league_opening == op.league_opening else "")
    listing = f"""<section class="list"><div class="listhead"><b>Who holds it</b>
    <span>Own rounds with it after the buy phase</span></div>{holders}
    <div class="agent"><span class="agent-name">Angles it kills from</span><span class="agent-meta">{league}</span></div>{angles}</section>"""
    if not op.angles:  # nothing to draw: the list alone
        return f'{head}<div class="grid solo" style="grid-template-columns:minmax(0,1fr);max-width:760px">{listing}</div></section>'
    return f"""{head}
<div class="grid solo">
  <section class="screen"><div class="cap"><b>{r.map_name.title()}, the angles its kills come from</b>
    <span class="capr"><span>Shooter's location to the victims'</span><button class="fs noprint" type="button" hidden aria-label="Show the map and the list full screen">Full screen</button></span></div>
    <div class="mapwrap"><svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="Operator angles on {r.map_name.title()}">
      <image href="{href}" x="{x0}" y="{y0}" width="{w}" height="{h}"/>
      <g>{_site_letters(r.map_name)}</g><g>{_callout_labels(r.map_name, box, _op_positions(r))}</g><g>{_op_markers(r)}</g></svg></div></section>
  {listing}
</div></section>"""


CSS = """
:root { color-scheme:light dark;
  --bg:light-dark(#ffffff,#16191c); --steel:light-dark(#d5dbe0,#1f2428); --steel-2:light-dark(#e9edf0,#252a2f);
  --line:light-dark(#c4cbd2,#323940); --ink:light-dark(#0b0d0f,#f1f3f5); --ink-2:light-dark(#39414a,#b9c1c9);
  --ink-3:light-dark(#5b646d,#8f99a3); --alarm:#e8251a; --screen:#111316;
  --f0:light-dark(#257de0,#338ced); --f1:light-dark(#f47230,#e76624); --f2:light-dark(#00b894,#00a888);
  --lf3:light-dark(#8254b8,#b78be8);
  --head:"Inter Tight","Inter","Segoe UI",system-ui,sans-serif; --body:"Inter","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; min-width:0; }
:root[data-theme="light"] { color-scheme:light; } :root[data-theme="dark"] { color-scheme:dark; }
html { background:var(--bg); }
.theme { display:flex; flex:none; background:var(--bg); border:1px solid var(--line); border-radius:7px; padding:2px; gap:2px; }
.theme button { min-height:38px; padding:0 12px; border:0; border-radius:5px; background:transparent; cursor:pointer;
  font-weight:500; font-size:14px; color:var(--ink-2); }
.theme button:hover { background:var(--steel-2); color:var(--ink); }
.theme button[aria-pressed="true"] { background:var(--ink); color:var(--bg); }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 var(--body);
  -webkit-font-smoothing:antialiased; overflow-x:clip; }
button, select, input { font:inherit; color:inherit; }
:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
.top { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:14px max(5vw,16px);
  background:var(--steel); }
.brand { font:700 19px/1 var(--head); letter-spacing:-.01em; }
.brand span { font:500 15px var(--body); color:var(--ink-2); margin-left:10px; letter-spacing:0; }
.embedded .top { display:none; }
main { max-width:1240px; margin:0 auto; padding:36px max(5vw,16px) 56px; }
.embedded main { max-width:none; padding:28px 0 48px; }
.head { display:flex; justify-content:space-between; align-items:flex-start; gap:20px; }
.ctx { margin:0 0 6px; color:var(--ink-2); font-size:15px; }
h1 { font:600 clamp(32px,4.4vw,48px)/1.05 var(--head); letter-spacing:-.02em; margin:0; }
.subtitle { color:var(--ink-2); margin:10px 0 0; max-width:75ch; }
.print { flex:none; min-height:44px; padding:0 16px; border:1px solid var(--line); border-radius:6px; background:var(--bg);
  cursor:pointer; font-weight:500; }
.print:hover { background:var(--steel-2); }
.figs { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); margin:28px 0 0; border-top:1px solid var(--line);
  border-bottom:1px solid var(--line); }
.figs > div { padding:16px 20px 16px 0; }
.figs > div + div { padding-left:20px; border-left:1px solid var(--line); }
.figs b { display:block; font:600 clamp(28px,3.4vw,40px)/1.05 var(--head); letter-spacing:-.02em; }
.figs b.own { color:var(--alarm); }
.figs b.long { font-size:clamp(19px,2.1vw,30px); line-height:1.4; white-space:nowrap; }
.figs span { display:block; margin-top:6px; font-weight:500; }
.figs small { display:block; color:var(--ink-3); font-size:14px; }
.finding { margin:26px 0 30px; max-width:62em; }
.finding .lead { font:500 clamp(19px,2vw,23px)/1.35 var(--head); letter-spacing:-.01em; margin:0; }
.finding .note { color:var(--ink-2); margin:8px 0 0; }
.gameplan { max-width:900px; margin:16px 0 24px; padding:10px 0 12px; border-top:2px solid var(--ink); border-bottom:1px solid var(--line); }
.gameplan h2 { font-size:clamp(20px,2vw,24px); margin:0 0 6px; }
.gameplan ol { display:grid; gap:5px; margin:0; padding:0; list-style:none; }
.gameplan li { padding-left:40px; text-indent:-40px; color:var(--ink-2); overflow-wrap:anywhere; }
.gameplan li b { display:inline-block; min-width:40px; text-indent:0; color:var(--ink); font-variant-numeric:tabular-nums; }
.gameplan a { color:var(--ink-3); font-size:.9em; white-space:nowrap; }
.list .setup-note { margin:5px 18px 10px; max-width:75ch; font-size:14px; }
.filters { display:flex; flex-wrap:wrap; align-items:center; gap:10px 12px; padding:12px 14px; background:var(--steel);
  border-radius:8px 8px 0 0; }
.fsel { display:flex; align-items:center; gap:8px; font-size:14px; color:var(--ink-2); }
.fsel select { min-height:40px; font-size:15px; color:var(--ink); background:var(--bg); border:1px solid var(--line);
  border-radius:6px; padding:0 10px; max-width:220px; }
.toggles { display:flex; flex-wrap:wrap; gap:6px; }
.toggle { display:flex; align-items:center; gap:7px; min-height:40px; padding:0 12px; font-size:14px; border-radius:6px;
  background:var(--bg); border:1px solid var(--line); cursor:pointer; user-select:none; }
.toggle input { position:absolute; opacity:0; pointer-events:none; }
.toggle:has(input:focus-visible) { outline:2px solid var(--ink); outline-offset:2px; }
.toggle.off { background:transparent; color:var(--ink-3); text-decoration:line-through; }
.dot { width:10px; height:10px; border-radius:50%; flex:none; }
.dot.f0 { background:var(--f0); } .dot.f1 { background:var(--f1); } .dot.f2 { background:var(--f2); }
.dot.ring { border:1.5px dashed var(--ink-3); }
.fcount { margin-left:auto; color:var(--ink-2); font-size:14px; }
.reset { min-height:40px; padding:0 14px; border:1px solid var(--line); border-radius:6px; background:var(--bg); cursor:pointer; }
.grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); align-items:start;
  border:1px solid var(--steel); border-top:0; border-radius:0 0 8px 8px; }
.grid.solo { border-top:1px solid var(--steel); border-radius:8px; }
.screen { background:var(--screen); color:#d9dee3; border-radius:0 0 0 7px; position:sticky; top:0; }
.grid.solo .screen { border-radius:7px 0 0 7px; }
.ppgrid .screen { grid-column:1 / -1; border-radius:7px; }
.cap { display:flex; justify-content:space-between; gap:12px; padding:12px 16px 0; font-size:14px; color:#9aa3ac; }
.cap b { color:#eef1f3; font-weight:600; }
.mapwrap { padding:6px 10px 12px; }
.capr { display:flex; align-items:center; gap:10px; }
@media (max-width:560px) { .capr > span { display:none; } }
.row.flash, .oprow.flash { outline:3px solid var(--alarm, #e8251a); outline-offset:-3px; transition:outline-color .3s; }
.fs { min-height:30px; padding:0 10px; border:1px solid #3a424a; border-radius:6px; background:transparent; color:#d9dee3;
  font:500 13px var(--body); cursor:pointer; white-space:nowrap; } .fs:hover { background:#252b31; } .fs:focus-visible { outline:2px solid #ff7b6f; }
.grid:fullscreen { background:var(--bg); width:100vw; height:100vh; border:0; border-radius:0; align-items:stretch;
  grid-template-columns:minmax(0,1.7fr) minmax(360px,1fr); overflow:auto; }
.grid:fullscreen .screen { position:static; border-radius:0; display:flex; flex-direction:column; }
.grid:fullscreen .mapwrap { flex:1; min-height:0; display:flex; }
.grid:fullscreen .mapwrap svg { width:100%; height:100%; }
.grid.solo:fullscreen { grid-template-columns:minmax(0,1.7fr) minmax(360px,1fr); }
svg { width:100%; height:auto; display:block; }
.co { font-size:2.5px; fill:#8b939c; text-anchor:middle; letter-spacing:.06px; font-weight:500; }
.siteletter { font-size:13px; fill:#3e444c; text-anchor:middle; font-weight:800; }
.disc { stroke:#111316; stroke-width:.7; }
.aimline { stroke:currentColor; stroke-width:.9; } .aimhead { fill:currentColor; }
.thin { display:inline-block; margin-left:3px; padding:2px 6px; border:1px solid var(--line); border-radius:4px;
  color:var(--ink-3); font-size:11px; font-weight:500; white-space:nowrap; }
.outcome { color:var(--ink-2); font-size:12px; margin-top:5px; }
.lineup-row > .outcome { grid-column:2 / -1; margin:-5px 0 2px; }
.buy-note { margin:8px 0 0; color:var(--ink-2); font-size:13px; }
.formation-list, .sitehit-list { border-top:1px solid var(--line); max-width:900px; }
.formation-row, .sitehit-row { display:grid; grid-template-columns:minmax(140px,1fr) minmax(100px,1fr) minmax(210px,1.4fr);
  gap:12px; align-items:center; border-bottom:1px solid var(--line); padding:10px 0; font-size:14px; }
.sitehit-row { grid-template-columns:minmax(100px,.7fr) minmax(180px,1fr) minmax(240px,1.5fr); }
.formation-row b, .sitehit-row b { font-weight:650; }
.formation-row > span, .sitehit-row > span { color:var(--ink-2); }
.sitehit-row .afterplant { grid-column:2 / -1; color:var(--ink-2); }
.execute-site, .retake-row, .ultimate-row { border-top:1px solid var(--line); padding:12px 0; max-width:900px; color:var(--ink-2); line-height:1.55; }
.execute-site h3 { font:600 17px/1.3 var(--head); color:var(--ink); margin:0 0 5px; }
.execute-site p { margin:4px 0; }
.execute-site .exec-call, .retake-call { color:var(--ink); font-weight:600; }
.retake-row b { display:block; font-weight:500; }
.retake-call { display:block; margin-top:5px; }
.post-plant { grid-column:1 / -1; color:var(--ink-2); }
.plant-line { margin-top:5px; color:var(--ink-2); font-size:13px; }
.lineup-row > .plant-line { grid-column:2 / -1; }
.duel-row { display:grid; grid-template-columns:minmax(150px,.45fr) minmax(0,1.55fr); gap:4px 14px;
  border-top:1px solid var(--line); padding:12px 0; max-width:900px; }
.duel-row b { font-weight:650; }
.duel-row > span { color:var(--ink-2); }
.duel-row .sub { grid-column:2; }
.ppgrid { max-width:1100px; }
.ppm { color:var(--ink-2); }
.ppm.site-a { color:var(--f0); } .ppm.site-b { color:var(--f1); } .ppm.site-c { color:var(--f2); }
.ppm.site-other { color:var(--ink-3); }
.ppm circle { fill:currentColor; fill-opacity:.88; stroke:#111316; stroke-width:.7; }
.ppnum { font-size:2.7px; font-weight:700; fill:#fff; text-anchor:middle; pointer-events:none; }
.pplegend { display:flex; flex-wrap:wrap; gap:8px 18px; margin:9px 0 0; color:var(--ink-2); font-size:13px; }
.pplegend span { display:inline-flex; align-items:center; gap:6px; }
.ppdot { width:10px; height:10px; border-radius:50%; display:inline-block; background:var(--ink-3); }
.ppdot.site-a { background:var(--f0); } .ppdot.site-b { background:var(--f1); } .ppdot.site-c { background:var(--f2); }
.ppalt { max-width:90ch; color:var(--ink-2); font-size:14px; }
.tacticbar { height:7px; background:var(--steel); border-radius:4px; overflow:hidden; }
.tacticbar i { display:block; height:100%; background:var(--f0); border-radius:4px; }
.stacked { margin-top:12px; }
.call-list { max-width:1100px; }
.call-row { display:grid; grid-template-columns:minmax(70px,.5fr) minmax(140px,1fr) minmax(0,2.4fr); gap:6px 14px;
  align-items:center; padding:9px 0; border-bottom:1px solid var(--line); }
.call-row.against b { color:var(--ink-2); font-weight:600; }
.callbar { position:relative; display:flex; height:12px; background:var(--steel); border-radius:3px; }
.callbar i { display:block; height:100%; }
.callbar i:first-child { border-radius:3px 0 0 3px; } .callbar i:last-child { border-radius:0 3px 3px 0; }
.callbar .site-a, .ppdot.site-a { background:var(--f0); } .callbar .site-b { background:var(--f1); }
.callbar .site-c { background:var(--f2); } .callbar .site-other { background:var(--ink-2); }
.callbar .site-none, .ppdot.site-none { background:var(--ink-3); opacity:.55; }
.calltick { position:absolute; top:-4px; bottom:-4px; width:2px; margin-left:-1px; background:var(--ink); }
.tickdot { display:inline-block; width:2px; height:14px; background:var(--ink); }
.sitecalls h3 { margin:18px 0 4px; font-size:15px; }
.nocall { margin:8px 0; }
.disc.std { stroke:#eef1f3; stroke-width:.45; stroke-dasharray:1 .7; }
.discnum { font-size:3.5px; font-weight:700; fill:#0b0d0f; text-anchor:middle; pointer-events:none; }
.ring { fill:#111316; fill-opacity:.6; stroke:#9aa3ac; stroke-width:.45; stroke-dasharray:1.1 .8; }
.ringnum { font-size:3.2px; font-weight:600; fill:#c3c9cf; text-anchor:middle; pointer-events:none; }
.leader { stroke:#b9c1c9; stroke-width:.25; } .anchor { fill:#b9c1c9; }
.halo { fill-opacity:.13; stroke-opacity:.5; stroke-width:.35; stroke-dasharray:1 .8; }
.spot { cursor:pointer; transition:opacity .15s; }
.dim .spot:not(.hot) { opacity:.18; }
.spot.hot .disc, .spot.hot .ring { stroke:#fff; stroke-width:.8; }
.lineup.fam0 { color:var(--f0); } .lineup.fam1 { color:var(--f1); }
.lineup.fam2 { color:var(--f2); } .lineup.fam3 { color:var(--lf3); }
.lineup .lnline { stroke:currentColor; stroke-width:.7; } .lineup .lnhead, .lineup .lineupdot { fill:currentColor; }
.lineup .lineupdot { stroke:#111316; stroke-width:.7; } .lineup .lnlabel { font-size:2.9px; font-weight:700; fill:#0b0d0f; text-anchor:middle; }
.opmark { fill:#eef1f3; stroke:#111316; stroke-width:.6; } .opline { stroke:#eef1f3; stroke-width:.55; } .ophead { fill:#eef1f3; } .opnum { font-size:2.9px; font-weight:700; fill:#0b0d0f; text-anchor:middle; }
.list { padding:4px 0 10px; }
.listhead { display:flex; justify-content:space-between; align-items:baseline; gap:12px; padding:14px 18px 6px; }
.listhead b { font:600 17px var(--head); } .listhead span { color:var(--ink-3); font-size:14px; text-align:right; }
.agent { display:flex; justify-content:space-between; align-items:baseline; gap:10px; padding:16px 18px 4px; }
.agent-name { font:600 16px var(--head); } .agent-meta { color:var(--ink-3); font-size:14px; text-align:right; }
.figs b, .stat b, .frac { font-variant-numeric:tabular-nums; }
.loc { color:var(--ink); font-weight:500; }
.grid > .screen + .list { contain:size; align-self:stretch; overflow-y:auto; position:relative; scrollbar-gutter:stable; }
.grid > .screen + .list::after { content:""; display:block; position:sticky; bottom:0; height:36px; margin-top:-36px;
  background:linear-gradient(transparent, var(--bg)); pointer-events:none; }
.row { display:grid; grid-template-columns:26px minmax(0,1fr) 108px 118px; gap:14px; align-items:center;
  padding:10px 18px; border-top:1px solid var(--steel-2); }
.row:hover, .row.hot { background:var(--steel-2); }
.row.layer-league { color:var(--ink-2); }
.lineup-row { display:grid; grid-template-columns:30px minmax(0,1.4fr) 108px minmax(0,1fr); gap:12px; align-items:center;
  padding:10px 18px; border-top:1px solid var(--steel-2); }
.lnnum { color:var(--ink-2); font-size:13px; font-weight:700; }
.lineup-tag { border:1px solid var(--line); color:var(--ink-2); }
.lineup-key { display:flex; flex-wrap:wrap; gap:4px 14px; padding:2px 18px 8px; color:var(--ink-2); font-size:13px; }
.lineup-key span { display:inline-flex; align-items:center; gap:6px; }
.ldot { width:9px; height:9px; border-radius:50%; display:inline-block; }
.ldot.lf0 { background:var(--f0); } .ldot.lf1 { background:var(--f1); }
.ldot.lf2 { background:var(--f2); } .ldot.lf3 { background:var(--lf3); }
.lineup-explain { color:var(--ink-2); margin:-4px 0 14px; max-width:80ch; }
.num { width:24px; height:24px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:12px; font-weight:700; color:#0b0d0f; }
.num.f0 { background:var(--f0); } .num.f1 { background:var(--f1); } .num.f2 { background:var(--f2); }
.bar span.lf0 { background:var(--f0); } .bar span.lf1 { background:var(--f1); }
.bar span.lf2 { background:var(--f2); } .bar span.lf3 { background:var(--lf3); }
.num.ringed { border:1.5px dashed var(--ink-3); color:var(--ink-2); background:transparent; }
.ab { font-weight:600; } .sub { color:var(--ink-3); font-size:14px; }
.reason { color:var(--ink-2); font-size:13px; margin-top:4px; }
.coverage { color:var(--ink-2); margin:7px 0 0; font-size:14px; max-width:90ch; }
.tag { display:inline-block; font-size:13px; font-weight:600; line-height:1; padding:4px 7px; border-radius:4px; margin-left:3px;
  vertical-align:1px; white-space:nowrap; }
.tag.own { background:var(--alarm); color:#fff; }
.tag.std { background:var(--steel); color:var(--ink-2); }
.tag.ref { border:1px dashed var(--ink-3); color:var(--ink-3); padding:3px 6px; }
.thin { font-size:13px; font-weight:600; color:var(--ink-2); background:var(--steel); border-radius:4px; padding:3px 7px; margin-left:8px; }
.bar { height:6px; background:var(--steel); border-radius:3px; overflow:hidden; }
.bar span { display:block; height:100%; border-radius:3px; background:var(--ink-3); }
.bar span.f0 { background:var(--f0); } .bar span.f1 { background:var(--f1); } .bar span.f2 { background:var(--f2); }
.frac { font-size:14px; margin-top:5px; } .frac span { color:var(--ink-3); }
.when { font-size:15px; }
.counter { grid-column:2 / -1; font-size:14.5px; color:var(--ink-2); margin:0 0 2px; }
.counter b { color:var(--ink); font-weight:600; }
.empty-f { padding:16px 18px; color:var(--ink-3); }
.key { display:flex; flex-wrap:wrap; gap:6px 18px; padding:2px 18px 10px; font-size:13.5px; color:var(--ink-2); }
.key .tag { margin:0 6px 0 0; }
.brief, .printonly { display:none; }
.hide { display:none !important; }
h2 { font:600 clamp(24px,2.6vw,30px)/1.15 var(--head); letter-spacing:-.015em; margin:52px 0 14px; }
.opnote { color:var(--ink-2); margin:-4px 0 16px; max-width:75ch; }
.oplead { font:600 19px/1.4 var(--head); margin:-4px 0 12px; max-width:80ch; }
.bands { overflow-wrap:anywhere; } .bandpart { white-space:nowrap; }
.vod { grid-column:2 / -1; margin-top:6px; font-size:14px; } .vod summary { cursor:pointer; color:var(--ink-2); font-weight:500; min-height:28px; }
.vod ul { margin:4px 0 2px; padding-left:18px; color:var(--ink-2); } .vod li { margin:2px 0; } .vod .sub { margin:2px 0 0; }
.row.cfilter .frac b::after { content:" *"; color:var(--ink-3); }
.oprow { display:grid; grid-template-columns:minmax(0,1.4fr) 120px minmax(0,1.1fr); gap:12px; align-items:center;
  padding:10px 18px; border-top:1px solid var(--steel-2); }
.oprow.spot-row { grid-template-columns:30px minmax(0,1.2fr) minmax(0,1.6fr); }
.opn { width:26px; height:22px; border-radius:4px; background:var(--ink); color:var(--bg); display:flex; align-items:center;
  justify-content:center; font-size:12px; font-weight:700; }
.plain { color:var(--ink-2); max-width:75ch; margin:0; } .plain a { color:var(--ink); }
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:0 28px; }
.stat { border-top:1px solid var(--line); padding:16px 0 8px; }
.stat b { display:block; font:600 clamp(32px,3.6vw,44px)/1 var(--head); letter-spacing:-.02em; }
.stat h3 { font:600 17px/1.3 var(--head); margin:8px 0 6px; }
.stat p { margin:0; color:var(--ink-2); font-size:15px; }
.evidence { color:var(--ink-2); font-size:15px; padding-left:20px; margin:0; max-width:90ch; } .evidence li { margin:6px 0; }
.tip { position:fixed; pointer-events:none; background:#0b0d0f; color:#eef1f3; border-radius:6px; padding:10px 12px;
  font-size:14px; max-width:300px; box-shadow:0 8px 24px rgba(0,0,0,.3); opacity:0; transition:opacity .1s; }
.tip b { display:block; margin-bottom:2px; } .tip .m { color:#b9c1c9; }
@media (max-width: 1000px) { .grid { grid-template-columns:minmax(0,1fr); } .screen { position:static; border-radius:0; }
  .grid > .screen + .list { contain:none; overflow:visible; } .grid > .screen + .list::after { display:none; }
  .figs { grid-template-columns:repeat(2,minmax(0,1fr)); } .figs > div:nth-child(3) { border-left:0; padding-left:0; }
  .figs > div:nth-child(n+3) { border-top:1px solid var(--line); } }
@media (max-width: 640px) { .row { grid-template-columns:26px minmax(0,1fr); gap:8px 12px; padding:14px; } .row .when { display:none; }
  .row .num { align-self:start; } .row .share { grid-column:2; display:flex; align-items:center; gap:12px; }
  .row .share .bar { flex:1; } .row .share .frac { margin:0; white-space:nowrap; } .row .reason { margin-top:6px; }
  .sitehit-row { grid-template-columns:minmax(80px,.65fr) minmax(100px,1fr); }
  .sitehit-row .site-result { grid-column:2; }
  .duel-row { grid-template-columns:minmax(0,1fr); }
  .duel-row .sub { grid-column:1; }
  .lineup-row { grid-template-columns:30px minmax(0,1fr); gap:6px 10px; }
  .lineup-row .share, .lineup-row .when, .lineup-row .vod { grid-column:2; }
  .formation-row, .sitehit-row { grid-template-columns:minmax(0,1fr); gap:4px; padding:8px 0; }
  .call-row { grid-template-columns:minmax(0,1fr); gap:5px; padding:8px 0; }
  .sitehit-row .afterplant { grid-column:1; }
  .oprow, .oprow.spot-row { grid-template-columns:minmax(0,1fr); } .head { flex-direction:column; } }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
@media screen { h1, h2, h3 { text-wrap:balance; } p, li, dd, small, .sub, .reason, .outcome, .counter, .coverage { text-wrap:pretty; } }
@media screen and (max-width: 1000px) { .figs > div:last-child:nth-child(odd) { grid-column:1 / -1; border-left:0; padding-left:0; } }
@media print {
  @page { size:A4 landscape; margin:9mm 10mm; }
  :root, :root[data-theme] { color-scheme:light; }
  body { font-size:10.5px; line-height:1.4; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
  .top, .filters, .print, .tip, .theme, .noprint { display:none !important; }
  .printonly { display:block !important; }
  main, .embedded main { max-width:none; padding:0; }
  .brief { display:flex !important; justify-content:space-between; align-items:baseline; border-bottom:2px solid #0b0d0f;
    padding-bottom:4px; margin-bottom:8px; font:700 11px var(--head); letter-spacing:.08em; text-transform:uppercase; }
  .brief span { font-weight:500; letter-spacing:.02em; color:#39414a; }
  .ctx { display:none; }
  h1 { font-size:22px; } .subtitle { margin-top:3px; font-size:10.5px; }
  .figs { grid-template-columns:repeat(5,minmax(0,1fr)); margin-top:8px; }
  .figs > div, .figs > div + div { padding:5px 12px; border-left:1px solid var(--line); border-top:0; }
  .figs > div:first-child { border-left:0; padding-left:0; }
  .figs b { font-size:19px; } .figs span { margin-top:2px; } .figs small { font-size:10px; }
  .finding { margin:8px 0 10px; padding:6px 0 6px 10px; border-left:3px solid var(--alarm); max-width:none; }
  .finding .lead { font-size:13.5px; }
  .gameplan { max-width:none; margin:12px 0 7px; padding:8px 0; break-inside:avoid; }
  .gameplan h2 { font-size:17px; margin:0 0 6px; }
  .gameplan ol { gap:7px; }
  .gameplan li { font-size:13px; line-height:1.4; padding-left:34px; text-indent:-34px; }
  .gameplan li b { min-width:34px; }
  .gameplan a { font-size:10.5px; }
  .gameplan ~ .grid:has(> #setups) { break-before:page; }  /* page 1 is the plan; the map would not fit under it */
  .list .setup-note { margin:4px 12px 6px; font-size:10.5px; } .buy-note { font-size:10.5px; }
  h2 { font-size:15px; margin:14px 0 6px; break-after:avoid; }
  .grid { grid-template-columns:minmax(0,1fr) minmax(0,1.2fr); border:1px solid var(--line); border-radius:6px; }
  .grid.solo { border:1px solid var(--line); }
  .screen { position:static; background:#fff; color:#39414a; border-radius:6px 0 0 6px; border-right:1px solid var(--line);
    break-inside:avoid; }
  .cap { color:#5b646d; padding:8px 10px 0; font-size:10.5px; } .cap b { color:#0b0d0f; }
  .mapwrap { padding:4px 8px 8px; }
  .mapwrap svg { max-height:118mm; width:auto; max-width:100%; margin:0 auto; }
  .mapwrap image { filter:invert(1) brightness(1.04); }
  .co { fill:#4a525a; } .siteletter { fill:#d0d4d8; }
  .ring { fill:#fff; fill-opacity:1; stroke:#5b646d; } .ringnum { fill:#39414a; }
  .disc { stroke:#fff; } .disc.std { stroke:#0b0d0f; }
  .leader { stroke:#5b646d; } .anchor { fill:#5b646d; } .halo { fill-opacity:.18; }
  .opmark { fill:#0b0d0f; stroke:#fff; } .opnum { fill:#fff; } .opline { stroke:#0b0d0f; } .ophead { fill:#0b0d0f; }
  .listhead { padding:8px 12px 4px; } .listhead b { font-size:13px; } .listhead span { font-size:10px; }
  .key { padding:2px 12px 6px; font-size:10px; gap:4px 14px; } .key .tag { font-size:9.5px; padding:2px 5px; }
  .agent { padding:8px 12px 2px; } .agent-name { font-size:12.5px; } .agent-meta { font-size:10px; }
  .row { grid-template-columns:20px minmax(0,1fr) 84px 92px; gap:8px; padding:5px 12px; }
  .lineup-key { padding:2px 12px 6px; font-size:9.5px; gap:4px 10px; }
  .lineup-row { grid-template-columns:26px minmax(0,1.2fr) 76px minmax(0,1fr); gap:8px; padding:5px 12px; }
  .lineup-row .vod { grid-column:2 / -1; }
  .num { width:18px; height:18px; font-size:10px; } .tag { font-size:9.5px; padding:2px 5px; }
  .sub, .frac, .when, .counter, .row .reason, .row .outcome { font-size:10px; }
  .oprow { padding:5px 12px; } .oprow.spot-row { grid-template-columns:26px minmax(0,1.2fr) minmax(0,1.6fr); }
  .grid > .screen + .list { contain:none; overflow:visible; } .grid > .screen + .list::after { display:none; }
  .row, .lineup-row, .oprow, .agent, .figs, .finding, .gameplan, .key { break-inside:avoid; }
  .call-row { break-inside:avoid; padding:4px 0; font-size:10px; } .calltick, .tickdot { background:#0b0d0f; }
  .printfoot { margin-top:10px; padding-top:5px; border-top:1px solid var(--line); color:#5b646d; font-size:9.5px; }
}
"""

THEME_HEAD = ("<script>try{const t=localStorage.getItem('carryover-theme');"
              "if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch(e){}</script>")
THEME_TOGGLE = ('<div class="theme" role="group" aria-label="Colour theme">'
                '<button type="button" data-theme-set="auto" aria-pressed="true" title="Follow the system setting">Auto</button>'
                '<button type="button" data-theme-set="light" aria-pressed="false">Light</button>'
                '<button type="button" data-theme-set="dark" aria-pressed="false">Dark</button></div>')
THEME_JS = """
(() => {
  const KEY = 'carryover-theme';
  const get = () => { try { return localStorage.getItem(KEY) || 'auto'; } catch (e) { return 'auto'; } };
  const set = (doc, t) => { if (t === 'auto') delete doc.documentElement.dataset.theme; else doc.documentElement.dataset.theme = t; };
  const apply = t => {
    set(document, t);
    document.querySelectorAll('[data-theme-set]').forEach(b => b.setAttribute('aria-pressed', b.dataset.themeSet === t));
    document.querySelectorAll('iframe').forEach(f => { try { if (f.contentDocument) set(f.contentDocument, t); } catch (e) {} });
  };
  document.querySelectorAll('[data-theme-set]').forEach(b => b.addEventListener('click', () => {
    try { localStorage.setItem(KEY, b.dataset.themeSet); } catch (e) {}
    apply(b.dataset.themeSet);
  }));
  window.addEventListener('storage', e => { if (e.key === KEY) apply(get()); });
  window.carryoverTheme = () => apply(get());
  apply(get());
})();
"""

JS = """
const tips = JSON.parse(document.getElementById('tipdata').textContent);
const tip = document.getElementById('tip'), svg = document.querySelector('svg');
// Full screen: the map and its list together; the tooltip moves inside, since only that part is shown.
if (document.fullscreenEnabled) document.querySelectorAll('.fs').forEach(b => {
  b.hidden = false;
  b.addEventListener('click', () => {
    const g = b.closest('.grid');
    if (document.fullscreenElement) document.exitFullscreen(); else g.requestFullscreen();
  });
});
document.addEventListener('fullscreenchange', () => {
  const g = document.fullscreenElement;
  (g || document.body).appendChild(tip);
  document.querySelectorAll('.fs').forEach(b => {
    const on = g && g.contains(b);
    b.textContent = on ? 'Exit full screen' : 'Full screen';
    b.setAttribute('aria-label', on ? 'Exit full screen' : 'Show the map and the list full screen');
  });
});
function hot(n, on) {
  document.querySelectorAll('[data-n="' + n + '"]').forEach(el => el.classList.toggle('hot', on));
  svg.classList.toggle('dim', on);
}
document.querySelectorAll('.spot, .row').forEach(el => {
  const n = el.dataset.n;
  el.addEventListener('mouseenter', () => hot(n, true));
  el.addEventListener('mouseleave', () => { hot(n, false); tip.style.opacity = 0; });
});
document.querySelectorAll('.spot').forEach(el => el.addEventListener('mouseenter', () => {
  const row = document.querySelector('.list .row[data-n="' + el.dataset.n + '"]'), list = row && row.closest('.list');
  if (!list || list.scrollHeight <= list.clientHeight + 1) return;
  const top = row.offsetTop, bottom = top + row.offsetHeight;
  if (top < list.scrollTop || bottom > list.scrollTop + list.clientHeight)
    list.scrollTo({top: Math.max(top - list.clientHeight / 3, 0), behavior: 'smooth'});
}));
document.querySelectorAll('.spot').forEach(el => el.addEventListener('mousemove', e => {
  const d = tips[el.dataset.n];
  tip.innerHTML = '<b>' + d.t + '</b><div>' + d.l + '</div><div class="m">' + d.s + '</div><div class="m">' + d.w +
    '</div><div class="m">' + d.p + '</div>';
  tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; tip.style.opacity = 1;
}));
const rows = [...document.querySelectorAll('.list .row[data-n]')];
const lineupRows = [...document.querySelectorAll('.lineup-row[data-ln]')];
const siteHitRows = [...document.querySelectorAll('.sitehit-row[data-sitebuy]')];
// tacticalCounts:start
function filteredPair(context, patch, buy, fallbackPatch, fallbackBuy) {
  if (!patch && !buy) return null;
  const entries = Object.entries(context || {}).filter(([key]) => {
    const parts = key.split('|');
    return (!patch || parts[0] === patch) && (!buy || parts[1] === buy);
  });
  if (entries.length) return entries.reduce((sum, entry) => [sum[0] + entry[1][0], sum[1] + entry[1][1]], [0, 0]);
  if (patch && !buy && fallbackPatch && fallbackPatch[patch]) return fallbackPatch[patch];
  if (buy && !patch && fallbackBuy && fallbackBuy[buy]) return fallbackBuy[buy];
  return null;
}
function filteredOutcome(data, patch, buy) {
  const entries = Object.entries(data || {}).filter(([key]) => {
    const parts = key.split('|');
    return (!patch || parts[0] === patch) && (!buy || parts[1] === buy);
  });
  if (!entries.length) return null;
  return entries.reduce((sum, entry) => sum.map((value, i) => value + entry[1][i]), [0, 0, 0, 0]);
}
function filteredSiteHit(context, buy) {
  return buy && context && context[buy] ? context[buy] : null;
}
// tacticalCounts:end
function filteredContext(el, f) {
  const comp = f.comp ? JSON.parse(el.dataset.comp || '{}')[f.comp] : null;
  const context = (f.patch || f.buy)
    ? filteredPair(JSON.parse(el.dataset.context || '{}'), f.patch, f.buy,
      JSON.parse(el.dataset.patch || '{}'), JSON.parse(el.dataset.buy || '{}')) : null;
  if ((f.comp && !comp) || ((f.patch || f.buy) && !context)) return {ok:false, pair:null};
  if (comp && context) return {ok:true, pair:[Math.min(comp[0], context[0]), Math.min(comp[1], context[1])]};
  return {ok:true, pair:comp || context};
}
function updateShare(el, pair, filtered) {
  const frac = el.querySelector('.frac'), bar = el.querySelector('.bar span');
  if (!frac) return;
  if (!frac.dataset.orig) { frac.dataset.orig = frac.innerHTML; if (bar) bar.dataset.orig = bar.style.width; }
  if (filtered && pair && pair[1]) {
    frac.innerHTML = '<b>' + Math.round(100 * pair[0] / pair[1]) + '%</b> <span>' + pair[0] + '/' + pair[1] + '</span>';
    if (bar) bar.style.width = Math.min(100, 100 * pair[0] / pair[1]) + '%';
  } else {
    frac.innerHTML = frac.dataset.orig;
    if (bar) bar.style.width = bar.dataset.orig;
  }
}
function updateOutcome(el, f) {
  const target = el.querySelector('.outcome');
  if (!target) return;
  const data = JSON.parse(el.dataset.out || '{}');
  const value = (f.patch || f.buy) ? filteredOutcome(data, f.patch, f.buy)
    : Object.values(data).reduce((sum, x) => sum.map((v, i) => v + x[i]), [0, 0, 0, 0]);
  if (!value || !Object.keys(data).length) return;
  const [won, count, wonWithout, without] = value;
  const minimum = Number(el.dataset.outMin || 0);
  target.textContent = count && without === 0 ? 'used in every round: nothing to compare'
    : without < minimum ? 'too few rounds without it to compare'
    : count < minimum ? 'too few rounds with it to compare'
    : 'won ' + won + ' of ' + count + ' with it (' + Math.round(100 * won / count) + '%) · '
      + wonWithout + ' of ' + without + ' without (' + Math.round(100 * wonWithout / without) + '%)';
}
function updateSiteHits(buy) {
  siteHitRows.forEach(row => {
    const value = filteredSiteHit(JSON.parse(row.dataset.sitebuy || '{}'), buy);
    if (!value) return;
    const [count, total, won, median] = value, noPlant = row.dataset.zone === 'no plant';
    const countNode = row.querySelector('.site-count'), resultNode = row.querySelector('.site-result');
    if (!countNode || !resultNode) return;
    const share = total ? Math.round(100 * count / total) : 0;
    countNode.textContent = noPlant
      ? count + ' of ' + total + ' attack rounds (' + share + '%)'
      : count + ' of ' + total + ' attack rounds with a plant here (' + share + '%)';
    if (noPlant) resultNode.textContent = 'Won ' + won + ' of ' + count + ' rounds'
      + (count ? ' (' + Math.round(100 * won / count) + '%)' : '');
    else resultNode.textContent = count
      ? 'Median ' + Math.floor(median / 60) + ':' + String(Math.round(median) % 60).padStart(2, '0')
        + ' after the buy phase across ' + count + ' plants · won ' + won + ' of ' + count
        + ' (' + Math.round(100 * won / count) + '%)'
      : 'No plants in this buy type.';
  });
}
function applyFilters() {
  const f = {};
  document.querySelectorAll('#filters select').forEach(s => f[s.dataset.f] = s.value);
  const famOff = new Set([...document.querySelectorAll('#filters input[data-fam]')].filter(c => !c.checked).map(c => c.dataset.fam));
  const leagueOn = document.querySelector('#filters input[data-league]').checked;
  document.querySelectorAll('#filters .toggle').forEach(l => l.classList.toggle('off', !l.querySelector('input').checked));
  const base = el => !famOff.has(el.dataset.fam) && (!f.agent || el.dataset.agent === f.agent)
    && (!f.ability || el.dataset.ability === f.ability);
  const shown = new Set(), withPlayer = new Set(), ctx = f.comp || f.patch || f.buy;
  rows.filter(el => el.dataset.layer !== 'league').forEach(el => {
    const value = filteredContext(el, f), ok = value.ok;
    updateShare(el, value.pair, ctx && ok); updateOutcome(el, f);
    el.classList.toggle('cfilter', Boolean(ctx && ok));
    if (ok && base(el) && (!f.player || el.dataset.players.split('|').includes(f.player))) {
      shown.add(el.dataset.n); withPlayer.add(el.dataset.agent);
    }
  });
  rows.filter(el => el.dataset.layer === 'league').forEach(el => {
    if (!ctx && leagueOn && base(el) && (!f.player || withPlayer.has(el.dataset.agent))) shown.add(el.dataset.n);
  });
  document.querySelectorAll('[data-n]').forEach(el => el.classList.toggle('hide', !shown.has(el.dataset.n)));
  let shownLineups = 0;
  lineupRows.forEach(el => {
    const value = filteredContext(el, {patch:f.patch, buy:f.buy, comp:f.comp});
    const ok = value.ok && !f.comp && (!f.agent || el.dataset.agent === f.agent)
      && (!f.ability || el.dataset.ability === f.ability)
      && (!f.player || el.dataset.players.split('|').includes(f.player));
    updateShare(el, value.pair, Boolean(ctx && ok)); updateOutcome(el, f);
    el.classList.toggle('hide', !ok);
    if (ok) shownLineups++;
    document.querySelectorAll('.lineup[data-ln="' + el.dataset.ln + '"]').forEach(mark => mark.classList.toggle('hide', !ok));
  });
  document.querySelectorAll('.list .agent[data-agent]').forEach(h => h.classList.toggle('hide',
    !rows.some(el => el.dataset.agent === h.dataset.agent && shown.has(el.dataset.n))));
  const league = rows.filter(el => el.dataset.layer === 'league');
  const nOwn = rows.length - league.length, sLeague = league.filter(el => shown.has(el.dataset.n)).length;
  document.getElementById('fcount').textContent = (shown.size === rows.length
    ? nOwn + (nOwn === 1 ? ' set-up' : ' set-ups')
      + (league.length ? ' + ' + league.length + ' league reference' + (league.length === 1 ? '' : 's') : '')
    : 'Showing ' + (shown.size - sLeague) + ' of ' + nOwn + (nOwn === 1 ? ' set-up' : ' set-ups')
      + (league.length ? ' + ' + sLeague + ' of ' + league.length + ' league reference' + (league.length === 1 ? '' : 's') : ''))
    + (lineupRows.length ? ' · ' + shownLineups + ' of ' + lineupRows.length + ' lineups' : '')
    + (ctx ? ' · * share over rounds with this ' + [f.comp && 'composition', f.patch && 'patch', f.buy && 'buy type'].filter(Boolean).join(' and ') : '');
  document.getElementById('fempty').classList.toggle('hide', shown.size > 0 || !rows.length);
  updateSiteHits(f.buy);
}
document.querySelectorAll('#filters select, #filters input').forEach(el => el.addEventListener('change', applyFilters));
document.getElementById('freset').addEventListener('click', () => {
  document.querySelectorAll('#filters select').forEach(s => s.value = '');
  document.querySelectorAll('#filters input').forEach(c => c.checked = true);
  applyFilters();
});
document.querySelectorAll('.print').forEach(b => b.addEventListener('click', () => window.print()));
if (window.self !== window.top) document.querySelectorAll('.print').forEach(b => b.hidden = true);
if (rows.length || lineupRows.length || siteHitRows.length) applyFilters();
"""


TAG_WORDS = {"own": f"Their own (other teams set it here in under {utility.OWN_MAX_LEAGUE:.0%} of their rounds)",
             "standard": (f"Standard (theirs, and within 6 m of one of the league's main set-ups; Toxic Screen "
                          f"within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees, or used there in "
                          f"{utility.OWN_MAX_LEAGUE:.0%} or more of league rounds; on defense the headline prefers "
                          "an established readable aim or non-thrown set-up)"),
             "league": "League reference only (usual elsewhere, not used by them)"}


def facts(r: Report) -> dict:
    """The report as plain lines, for the hosted assistant: the same aggregates the page shows, no positions.
    Tags in brackets ([3], [O1], [Op]) are the ones a reader sees on the page."""
    word = utility.SIDES[r.side]
    lines = [f"{r.kicker}. {r.subtitle}", f"Headline: {r.lead} {r.lead_note}".strip()]
    if r.coverage:
        lines.append(r.coverage)
    lines += [f"Figure: {label}: {value}" + (f" ({note})" if note else "") for value, label, note in r.kpis]
    buy_summary = _buy_distribution_text(r.buy_counts)
    if buy_summary:
        lines.append(buy_summary)
        lines.append(f"Buy rules: pistol on rounds {utility.PISTOL_ROUNDS[0]} and {utility.PISTOL_ROUNDS[1]}; otherwise eco below "
                     f"{utility.BUY_ECO} mean loadout, force below {utility.BUY_FULL}, full at or above {utility.BUY_FULL}. "
                     "Loadout is averaged across the team at freeze-end.")
    plan = game_plan(r)
    if plan:
        lines.append("Game plan, the points to prepare first" + (" (what opponents can see of us)" if r.self_scout else "") + ":")
        lines.extend(f"[{line['tag']}] {line['text']}" for line in plan)
    by_agent = {a["agent"]: a for a in r.agents}
    for agent in dict.fromkeys(it.spot.agent for it in r.items):
        a = by_agent.get(agent, {})
        if a.get("rounds"):
            thin = "; thin evidence (fewer than %d series)" % THIN_SERIES if a["series"] < THIN_SERIES else ""
            lines.append(f"Agent {agent.title()}: played by {a.get('players', '') or 'unknown'}; {a['rounds']} {word} "
                         f"rounds and {a['series']} series with this agent{thin}.")
    if any(_overall_outcome(item.spot.outcome) for item in r.items if item.layer != "league") or any(
            _overall_outcome(lineup.outcome) for lineup in r.lineups):
        lines.append("Rounds without it include rounds where the player set up elsewhere.")
    for it in r.items:
        s = it.spot
        band, frac = s.timing
        whose = (f"league: {s.rounds} of {s.of_rounds} {word} rounds with {s.agent.title()} ({s.share:.0%})"
                 if it.layer == "league" else
                 f"{s.rounds} of {s.of_rounds} {word} rounds with {s.agent.title()} ({s.share:.0%}), "
                 f"by {' / '.join(s.players)}")
        league_here = f"; league here {it.league_rate:.0%}" if it.layer == "own" and it.league_rate is not None else ""
        display_spot = _display_spot(it)
        location = _spot_place_text(display_spot, it.layer, it.league_rate)
        location_text = location if s.ability in utility.THROWN_PLACED else f"at {location}"
        thin = f" thin: {s.series} series." if s.series < THIN_SERIES else ""
        line = (f"[{it.n}] {s.label} ({s.agent.title()}), {TAG_WORDS[it.layer]}{league_here}; "
                f"{_item_reason(it) + '; ' if it.layer != 'league' else ''}{location_text}; {whose}; "
                f"set {band} ({frac:.0%} of casts); {s.series} series.{thin}")
        outcome = None
        if it.layer != "league":
            line += (f" {'What an opponent may try' if r.self_scout else 'Counter idea'} (a suggestion, not a tested "
                     f"play): {_counter(display_spot, r.side, it.layer, it.league_rate)}")
            outcome = _overall_outcome(s.outcome)
            if r.side == "attacker" and s.plants:
                line += " " + _plant_line(s.plants, getattr(s, "plants_without", {})) + "."
            if s.vod:
                line += " Rounds to check on VOD: " + "; ".join(_vod_text(v) for v in s.vod) + "."
            if len(s.by_patch) > 1:
                line += " By patch: " + "; ".join(f"{k}: {a} of {b} rounds" for k, (a, b) in s.by_patch.items()) + "."
            if len(s.by_comp) > 1 and not r.kicker.startswith("New roster"):
                line += " By composition: " + "; ".join(
                    f"{', '.join(x.title() for x in k.split('|'))}: {a} of {b} rounds" for k, (a, b) in s.by_comp.items()) + "."
        lines.append(line)
        if outcome is not None:
            lines.append(f"[{it.n}] Outcome: {_outcome_text(outcome)}.")
    lineup_suffixes = _lineup_suffixes(r.lineups, r.map_name)
    for n, lineup in enumerate(r.lineups, 1):
        toward = f", toward {lineup.toward}" if lineup.toward else ""
        thin = f" thin: {lineup.series} series." if lineup.series < THIN_SERIES else ""
        line = (f"[L{n}] Lineup: {lineup.label} ({lineup.agent.title()}), by {' / '.join(_named(lineup.players)) or 'unnamed players'}; "
                f"from {lineup.callout}{toward}{lineup_suffixes[n - 1]}; {lineup.rounds} of {lineup.of_rounds} {word} rounds "
                f"({lineup.share:.0%}); median {_lineup_time(lineup.t_med)}; {lineup.series} series.{thin}")
        outcome = _overall_outcome(lineup.outcome)
        if outcome is not None:
            line += " Outcome: " + _outcome_text(outcome) + "."
        if r.side == "attacker" and lineup.plants:
            line += " " + _plant_line(lineup.plants, getattr(lineup, "plants_without", {})) + "."
        if lineup.vod:
            line += " Rounds to check on VOD: " + "; ".join(_vod_text(v) for v in lineup.vod) + "."
        lines.append(line)
    if r.formation and r.formation.get("total"):
        total = r.formation["total"]
        for n, formation in enumerate(r.formation.get("top", []), 1):
            lines.append(f"[F{n}] Formation at 0:10 {formation['formation']}: {formation['rounds']} of {total} defense rounds "
                         f"({formation['share']:.0%}); won {formation['won']} of {formation['rounds']}.")
        stacked = r.formation.get("stacked", {})
        if stacked:
            lines.append(f"[F5] Stacked at 0:10: {_stack_text(stacked, total)}; won {stacked['won']} of {stacked['rounds']}.")
    if r.formation and r.formation.get("rotations") is not None:
        rotations = r.formation["rotations"]
        lines.append(f"[F6] Rotation: a defender changed site between 0:{utility.FORMATION_T:02d} and "
                     f"0:{utility.ROTATION_T:02d} in {rotations['rounds']} of {rotations['total']} defense rounds; "
                     f"{_rotation_moves(rotations['moves'], rotations['rounds'])}. Samples are the nearest within "
                     f"{utility.FORMATION_WINDOW} seconds of each time after the buy phase, not after game start.")
    if r.site_hits and r.site_hits.get("total"):
        total = r.site_hits["total"]
        for n, site in enumerate(r.site_hits.get("sites", []), 1):
            by_buy = "; ".join(f"{buy} {counts[0]} of {counts[1]} rounds" for buy, counts in site.get("by_buy", {}).items())
            post = next((row for row in (r.post_plant or {}).get("sites", []) if row["zone"] == site["zone"]), None)
            post_text = ""
            if post is not None:
                high, low = post["alive_high"], post["alive_low"]
                post_text = (f" Won after the plant with {post['alive_threshold']}+ alive: {high['won']} of "
                             f"{high['rounds']}; with {post['alive_threshold'] - 1} or fewer: {low['won']} of "
                             f"{low['rounds']}; {_league_after_plant(post['league'])}.")
            lines.append(f"[H{n}] {site['zone']} plant: {site['plants']} of {total} attack rounds "
                         f"({site['share']:.0%}); median {utility.clock(site['t_med'])} after the buy phase "
                         f"across {_count(site['plants'], 'plant')}; won {site['won']} of {site['plants']}. By buy: {by_buy}."
                         + post_text)
            after = site.get("after", post.get("after") if post is not None else None)
            if after is not None:
                lines.append(f"[A{n}] {_afterplant_text(after)}")
        no_plant = r.site_hits["without"]
        no_plant_rate = no_plant["won"] / no_plant["rounds"] if no_plant["rounds"] else 0
        by_buy = "; ".join(f"{buy} {counts[0]} of {counts[1]} rounds" for buy, counts in no_plant.get("by_buy", {}).items())
        lines.append(f"[H0] No plant: {no_plant['rounds']} of {total} attack rounds ({no_plant['share']:.0%}); "
                     f"won {no_plant['won']} of {no_plant['rounds']} ({no_plant_rate:.0%}). By buy: {by_buy}.")
    lines.extend(_site_call_facts(r))
    if r.executes is not None:
        for site in r.executes.get("too_few", []):
            lines.append(f"{site['zone']}: {_count(site['plants'], 'plant')}, too few to read an execute.")
        for n, site in enumerate(r.executes.get("sites", []), 1):
            pairs = []
            for pair in site.get("pairs", []):
                league = pair["league"]
                league_text = (f"league {league['share']:.0%}, {league['count']} of {league['total']}"
                               if league["total"] else "no league figure, 0 of 0")
                pairs.append(f"{pair['agent'].title()} {_ability_text(pair['ability'])} from "
                             f"{pair['callout']} {pair['count']} of {site['plants']}, "
                             f"{utility.clock(pair['median_before'])} before the plant ({league_text})")
            if not pairs:
                required = math.ceil(utility.EXEC_MIN_SHARE * site["plants"])
                pairs_text = f"no ability pair reached {required} of {site['plants']} plants ({utility.EXEC_MIN_SHARE:.0%})"
            else:
                pairs_text = "; ".join(pairs)
            lines.append(f"[E{n}] {site['zone']} · {site['plants']} plants on full buys and forces: "
                         + pairs_text + ".")
    if r.post_plant is not None and r.side == "defender":
        for n, site in enumerate(r.post_plant.get("sites", []), 1):
            high, low = site["alive_high"], site["alive_low"]
            share = site["plants"] / site["total_rounds"] if site["total_rounds"] else 0
            retake_plants = site.get("retake_plants", site["plants"])
            rate = site["won"] / retake_plants if retake_plants else 0
            league = site["league"]
            relation = _rate_relation(rate, league["share"]) if league["total"] else "compared with"
            league_pct = (f"{league['share']:.0%} ({league['won']} of {league['total']})"
                          if league["total"] else "no league figure (0 of 0)")
            defuse = _defuse_text(site)
            row_text = (f"opponents planted in {site['plants']} of {site['total_rounds']} defense rounds "
                        f"({share:.0%}); {_retake_result_text(site)}{defuse}; "
                        f"median plant time {utility.clock(site['t_med'])}; "
                        f"league {league['share']:.0%} ({league['won']} of {league['total']})" if league["total"] else
                        f"opponents planted in {site['plants']} of {site['total_rounds']} defense rounds "
                        f"({share:.0%}); {_retake_result_text(site)}{defuse}; "
                        f"median plant time {utility.clock(site['t_med'])}; no league figure (0 of 0)")
            row_text += (f"; with {utility.RETAKE_ALIVE}+ alive: won {high['won']} of {high['rounds']}; "
                         f"with {utility.RETAKE_ALIVE - 1} or fewer: won {low['won']} of {low['rounds']}.")
            if site.get("retake_setup") is not None:
                row_text += " " + _retake_setup_text(site["retake_setup"])
            retake_possessive = "Our" if r.self_scout else "Their"
            call_text = (f"{retake_possessive} {site['zone']} retake: no plant with a defender still alive."
                         if not retake_plants else
                         f"{retake_possessive} {site['zone']} retake: {site['won']} of {retake_plants}, {relation} "
                         f"the league's {league['share']:.0%}." if league["total"] else
                         f"{retake_possessive} {site['zone']} retake: {site['won']} of {retake_plants}, no league figure.")
            lines.append(f"[R{n}] {site['zone']} · {row_text} {call_text}")
        no_plant = r.post_plant.get("no_plant", {"rounds": 0, "won": 0})
        lines.append(f"[R0] No plant: won {no_plant['won']} of {no_plant['rounds']}.")
    position_map = (r.post_plant or {}).get("position_map")
    if position_map is not None:
        lines.append(_position_map_alt(position_map, r.side))
    if r.duels is not None:
        lines.extend(_first_duels_facts(r))
        league = r.duels.get("league", {})
        lines.append("League first kills by time band, other teams: " + "; ".join(
            f"{name} {count} of {total}" for name, (count, total) in league.items()) + ".")
    if r.ultimates is not None:
        for n, row in enumerate(r.ultimates.get("rows", []), 1):
            zones = ", ".join(f"{zone}: {count} of {row['rounds']}" for zone, count in row["zones"].items()) or "no measured cast zones"
            plant_word = "our plant" if r.self_scout else "their plant"
            after = (f"{row['after_plant']} of {row['rounds']} after {plant_word}" if r.side == "attacker" else
                     f"{row['after_plant']} of {row['rounds']} after the plant, during the retake")
            lines.append(f"[U{n}] {row['player']} · {_ability_text(row['ability'])}: {row['rounds']} of {row['of_rounds']} "
                         f"{word} rounds ({row['share']:.0%}), median {_ultimate_time(row['t_med'])}; {zones}; {after}.")
        lines.extend(f"{missing['agent'].title()}'s ultimate is not recorded in this data ({missing['player']})."
                     for missing in r.ultimates.get("missing", []))
    if r.pistol is not None:
        if r.side == "attacker":
            counts, top = _pistol_plant_text(r.pistol)
            top_text = f"; {top}" if top else ""
            lines.append(f"[P1] Attack pistols: won {r.pistol['won']} of {r.pistol['rounds']}; "
                         f"plant zones {counts}{top_text}.")
        else:
            lines.append(f"[P1] Defense pistols: won {r.pistol['won']} of {r.pistol['rounds']}; "
                         f"{_pistol_formation_text(r.pistol)}")
        lines.append(f"[P2] {_pistol_status_text(r.pistol, 'after_won')}. "
                     f"{_pistol_status_text(r.pistol, 'after_lost')}.")
    op = r.op
    if op is not None:
        operator_intro = op_lead(op, r.side) or _op_reference(op, r.side)
        if op.league_opening == op.league_opening:
            operator_intro += f" Other teams' Operator kills open the round in {op.league_opening:.0%} of cases."
        lines.append(f"[Op] Operator: {operator_intro}" + (f" {r.op_note}" if r.op_note else ""))
        for hd in op.holders:
            n, t_med = hd["kills"], hd.get("t_med", float("nan"))
            full_buys = _op_full_buy_text(hd)
            kills = (f"{n} kills, {hd.get('opening', 0)} opening kills, median {utility.clock(t_med)} into the round"
                     if n and t_med == t_med else "no kills with it")
            bands = _bands_text(hd.get("bands") or {}, n) if n >= utility.OP_MIN_KILLS else ""
            lines.append(f"[Op] {hd['name']} ({', '.join(a.title() for a in hd['agents'])}): Operator in {hd['op_rounds']} "
                         f"of {hd['rounds']} rounds ({hd['op_rounds'] / hd['rounds']:.0%})"
                         + (f", {full_buys}" if full_buys else "") + f"; {kills}"
                         + (f"; kills by time: {bands}" if bands else "") + ".")
        for k, a in enumerate(op.angles, 1):
            thin = f"; thin: {a.rounds} rounds" if a.rounds < THIN_SERIES else ""
            lines.append(f"[O{k}] Operator angle {_angle_name(a)}: {a.kills} kills in {a.rounds} rounds, {a.opening} "
                         f"opening, median {utility.clock(a.t_med)}{thin}"
                         + (f"; kills by time: {_bands_text(a.bands, a.kills)}" if a.bands else "")
                         + f"; by {' / '.join(a.players)}.")
        if op.angles:
            lines.append(OP_ANGLE_NOTE)
    if r.check:
        lines += [f"{r.check['title']}: {v} {t}. {x}" for v, t, x in r.check["cards"]]
    lines += [f"How far to trust it: {v} {t}. {x}" for v, t, x in r.trust]
    lines += [f"Data behind this page: {e}" for e in r.evidence]
    return {"title": r.title, "lines": lines}


def render(r: Report, floor_href: str | None = None, embedded: bool = False, method_href: str | None = None) -> str:
    """One self-contained page; for the hosted site the floor plan is a shared file and the page header is left
    to the coach page around it."""
    png, box = maps.floor_png(r.map_name, FLOOR, FLOOR_EDGE)
    x0, y0, w, h = box
    href = floor_href or "data:image/png;base64," + base64.b64encode(png).decode()
    word = utility.SIDES[r.side]
    kind = "roster" if r.kicker.startswith("New roster") else "self" if r.self_scout else "team"
    trust = "".join(f'<div class="stat"><b>{html.escape(v)}</b><h3>{html.escape(t)}</h3>'
                    f"<p>{html.escape(x)}</p></div>" for v, t, x in r.trust)
    check = ""
    if r.check:
        cards = "".join(f'<div class="stat"><b>{html.escape(v)}</b><h3>{html.escape(t)}</h3>'
                        f"<p>{html.escape(x)}</p></div>" for v, t, x in r.check["cards"])
        check = f'<h2>{html.escape(r.check["title"])}</h2><div class="stats">{cards}</div>'
    evidence = "".join(f"<li>{html.escape(e)}</li>" for e in r.evidence)
    if method_href:  # hosted: the method has its own page
        method = (f'<p class="plain">The method behind every report, the data source and how the trust figures are '
                  f'measured: <a href="{html.escape(method_href)}" target="_top">How the tactical numbers are made</a>.</p>')
    else:
        evidence += "".join(f"<li>{html.escape(e)}</li>" for e in method_notes(utility.SIDES[r.side]))
        method = ""
    own_label = "Their own"
    figs = "".join(f'<div><b{" class=own" if l == own_label and v != "0" else " class=long" if len(v) > 9 else ""}>{html.escape(v)}</b><span>{html.escape(l)}</span>'
                   f'<small>{html.escape(n)}</small></div>' for v, l, n in r.kpis)
    plan = game_plan(r)
    plan_title = {"roster": "Game plan, from their history", "self": "Game plan: what opponents can see"}.get(kind, "Game plan")
    plan_rows = "".join(
        f'<li data-tag="{line["tag"]}"><b>[{line["tag"]}] </b>{html.escape(line["text"])} '
        f'<a href="#{line["anchor"]}">see {html.escape(line["title"])}</a>'
        + "".join(f' · <a href="#{anchor}">see {html.escape(title)}</a>' for anchor, title in line.get("also", []))
        + '</li>'
        for line in plan)
    plan_html = (f'<section class="gameplan" id="gameplan"><h2>{plan_title}</h2><ol>{plan_rows}</ol></section>'
                 if plan else "")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(r.title)} · {r.map_name.title()} · Carryover</title>{THEME_HEAD}{FONTS}<style>{CSS}</style></head>
<body{' class="embedded"' if embedded else ''}>
<header class="top"><div class="brand">Carryover<span>VALORANT utility scouting</span></div>{THEME_TOGGLE}</header>
<main data-kind="{kind}" data-side="{r.side}">
<div class="brief">Carryover scouting brief<span>{html.escape(r.title)} \u00b7 {r.map_name.title()} \u00b7 {word.title()}</span></div>
<div class="head"><div><p class="ctx">{html.escape(r.kicker)} · {r.map_name.title()} · {word}</p>
<h1>{html.escape(r.title)}</h1><p class="subtitle">{html.escape(r.subtitle)}</p>{f'<p class="coverage">{html.escape(r.coverage)}</p>' if r.coverage else ''}</div>
<button type="button" class="print" title="Print, or save as PDF from the print dialog">Print or save PDF</button></div>
<div class="figs">{figs}</div>
{f'<p class="buy-note">{html.escape(_buy_distribution_text(r.buy_counts))}</p>' if r.buy_counts else ''}
<div class="finding"><p class="lead">{html.escape(r.lead)}</p></div>
{plan_html}
{_filters(r) if r.items or r.lineups or r.site_hits else ""}
<div class="grid{"" if r.items else " solo"}">
  <section class="screen"><div class="cap"><b>{r.map_name.title()}, set-up cast spots</b><span class="capr"><span>{word.title()} side</span><button class="fs noprint" type="button" hidden aria-label="Show the map and the list full screen">Full screen</button></span></div>
    <div class="mapwrap"><svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="Utility set-ups on {word} on {r.map_name.title()}">
      <image href="{href}" x="{x0}" y="{y0}" width="{w}" height="{h}"/>
      <g>{_site_letters(r.map_name)}</g><g>{_callout_labels(r.map_name, box, _marker_positions(r)[1] if r.items else None)}</g><g>{_markers(r)}</g></svg></div></section>
  <section class="list" id="setups"><div class="listhead"><b>Set-ups by agent</b>
    <span>Share of {word} rounds with that agent</span></div>{f'<p class="plain setup-note">{html.escape(r.lead_note)}</p>' if r.lead_note else ''}{_key() if r.items else ""}{_rows(r)}
    <div class="empty-f hide" id="fempty">No set-up matches these filters.</div></section>
</div>
{_lineups(r, href, box)}
{_formation_section(r)}
{_retakes_section(r)}
{_site_hits_section(r)}
{_pp_map(r, href, box, r.side)}
{_site_calls_section(r)}
{_executes_section(r)}
{_first_duels_section(r)}
{_ultimates_section(r)}
{_pistol_section(r)}
{_operator(r, href, box)}
<section class="noprint">{check}
{'<h2>How far to trust it</h2><div class="stats">' + trust + '</div>' if trust else ''}
<h2>{"Data behind this page" if method_href else "Evidence and method"}</h2><ul class="evidence">{evidence}</ul>{method}</section>
<p class="printfoot printonly">{html.escape(r.subtitle)} Set-up dots show cast positions; lineup arrows show the cast spot and aim direction, not landing points.
Counter ideas are suggestions drawn from the numbers, not tested plays. Method and trust figures are on the online report.</p>
</main>
<div class="tip" id="tip"></div>
<script type="application/json" id="tipdata">{_tooltip_data(r)}</script>
<script>{JS}</script>
<script>{THEME_JS}</script>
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


def _match_dates(pr: pd.DataFrame) -> pd.Series:
    if not pr.empty and "game_id" in pr:
        games = utility.games_meta()
        if "date" in games:
            dates = pr.game_id.map(games.date).dropna()
            if len(dates):
                return dates
    return pr.date.dropna() if "date" in pr else pd.Series(dtype=str)


def _span(pr: pd.DataFrame) -> str:
    dates = _match_dates(pr)
    return f"{_fmt(str(dates.min()))} to {_fmt(str(dates.max()))}" if len(dates) else "no matches"


def _own_voice(text: str) -> str:
    """A note about the opponent, turned to 'we' and 'our' for a self-scouting report."""
    for theirs, ours in (("They", "We"), ("they", "we"), ("Their", "Our"), ("their", "our")):
        text = re.sub(rf"\b{theirs}\b", ours, text)
    return text


def _teams_figure(names: list[str]) -> str:
    """The first two previous teams, and how many more the evidence list names."""
    more = len(names) - 2
    return ", ".join(names[:2]) + (f" and {more} more, listed at the end" if more > 0 else "")


def _teams_evidence(counts: list[tuple[str, int]], series: int, before: str) -> str:
    """The players' previous teams with their series; a series between two of these teams counts for both."""
    shared = sum(n for _, n in counts) - series
    note = (f" These add up to {sum(n for _, n in counts)}, not {series}: a series between two of these teams counts "
            "once for each." if shared > 0 else "")
    return ("Built from each player's own history before " + _fmt(before) + ", on these teams: "
            + ", ".join(f"{name} ({n} series)" for name, n in counts) + "." + note)


LATEST_NOTE = "on this map and side"
OP_ALL_AGENTS = "This part covers every agent these players held it on, not only the agents set above."


def _latest_match(pr: pd.DataFrame) -> str:
    dates = _match_dates(pr)
    return _fmt(str(dates.max())) if len(dates) else "-"


def _rounds(pr: pd.DataFrame) -> int:
    keys = ["series_id", "game_id", "round"]
    if "team_id" in pr:
        keys.append("team_id")
    return len(pr[keys].drop_duplicates())


def _buy_counts(pr: pd.DataFrame, map_name: str) -> dict[str, int]:
    keys = ["series_id", "game_id", "round", "team_id", "side"]
    if pr.empty or not set(keys).issubset(pr.columns):
        return {}
    contextual = utility.round_context(pr, map_name)
    if "buy" not in contextual:
        return {}
    counts = contextual.drop_duplicates(keys).buy.fillna("").value_counts().to_dict()
    return {**{kind: int(counts.get(kind, 0)) for kind in utility.BUY_TYPES},
            "unknown": int(counts.get("", 0))}


def _buy_distribution_text(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if not total:
        return ""
    labels = {"full": "Full buy", "force": "Force", "eco": "Eco", "pistol": "Pistol", "unknown": "Unclassified"}
    parts = [f"{labels[kind]} {count}/{total} ({count / total:.0%})" for kind, count in counts.items()
             if count or kind != "unknown"]
    return f"Buy type across {total} team-rounds: " + " · ".join(parts)


def _team_tactical_sections(map_name: str, team_id: str, side: str,
                            series: set[str]) -> tuple[dict | None, dict | None]:
    """Defense formations on a defense report, site hits on an attack report, over the report's own series."""
    team_rounds = utility.team_rounds(map_name)
    mine = (team_rounds[(team_rounds.team_id.astype(str) == str(team_id))
                        & team_rounds.series_id.astype(str).isin({str(s) for s in series})]
            if not team_rounds.empty else team_rounds)
    if side == "defender":
        defense = mine[mine.side == "defender"] if not mine.empty else mine
        early = utility.defender_samples(map_name)
        late = utility.defender_samples(map_name, utility.ROTATION_T)
        def restrict(samples):
            return (samples[(samples.team_id.astype(str) == str(team_id))
                            & samples.series_id.astype(str).isin({str(s) for s in series})]
                    if not samples.empty else samples)
        early, late = restrict(early), restrict(late)
        formation = utility.formations(early, defense, map_name)
        formation["rotations"] = utility.rotations(early, late, defense, map_name)
        return formation, None
    attack = mine[mine.side == "attacker"] if not mine.empty else mine
    plants = utility.plant_actions(map_name)
    if not plants.empty:
        plants = plants[plants.team_id.astype(str) == str(team_id)]
    return None, utility.site_hits(plants, attack, map_name)


def _team_site_calls(map_name: str, team_id: str, series: set[str], pr: pd.DataFrame,
                     league_pr: pd.DataFrame) -> dict:
    """Site calls and attack shapes for a team's attack rounds, against the report's league rounds."""
    keys = ["series_id", "game_id", "round", "team_id"]
    players = ["series_id", "game_id", "round", "player_id"]
    all_rounds = utility.team_rounds(map_name)
    attack = all_rounds[all_rounds.side == "attacker"] if not all_rounds.empty else all_rounds
    mine = (attack[(attack.team_id.astype(str) == str(team_id))
                   & attack.series_id.astype(str).isin({str(s) for s in series})] if not attack.empty else attack)
    identity = [key for key in (*keys, "side") if key in league_pr and key in attack]
    league_rounds = (attack.merge(league_pr[identity].drop_duplicates(), on=identity, how="inner")
                     if identity and not attack.empty else attack.iloc[0:0])
    plants = utility.plant_actions(map_name)
    own_plants = plants[plants.team_id.astype(str) == str(team_id)] if not plants.empty else plants

    def within(frame: pd.DataFrame, rounds: pd.DataFrame, on: list[str]) -> pd.DataFrame:
        if frame.empty or rounds.empty or not set(on).issubset(frame.columns) or not set(on).issubset(rounds.columns):
            return frame.iloc[0:0]
        return frame.merge(rounds[on].drop_duplicates(), on=on, how="inner")

    samples = {t: utility.side_samples(map_name, t, "attacker") for t in utility.SIGNAL_TIMES}
    casts = utility.all_casts(map_name, "attacker")
    own_out, own_sig = utility.site_signals(mine, own_plants, {t: within(s, mine, keys) for t, s in samples.items()},
                                            within(casts, pr, players), map_name)
    league_out, league_sig = utility.site_signals(
        league_rounds, plants, {t: within(s, league_rounds, keys) for t, s in samples.items()},
        within(casts, league_pr, players), map_name)
    result = utility.site_calls(own_out, own_sig, league_out, league_sig)
    shape_t = utility.SIGNAL_TIMES[1]
    at_shape = within(samples[shape_t], mine, keys)
    if not at_shape.empty:
        at_shape = at_shape[(at_shape.t - shape_t).abs() <= utility.SIGNAL_SAMPLE_TOL]
    shape_rounds = utility.add_plants(mine, utility.round_plants(own_plants, map_name)) if not mine.empty else mine
    result["shapes"] = utility.formations(at_shape, shape_rounds, map_name)
    return result


def _team_review_sections(map_name: str, team_id: str, side: str, series: set[str], pr: pd.DataFrame
                          ) -> tuple[dict, dict]:
    all_rounds = utility.team_rounds(map_name)
    mine = (all_rounds[(all_rounds.team_id.astype(str) == str(team_id))
                       & all_rounds.series_id.astype(str).isin({str(s) for s in series})]
            if not all_rounds.empty else all_rounds)
    scoped = mine[mine.side == side] if not mine.empty else mine
    openings = utility.opening_kills(utility.round_kills(map_name))
    duels = utility.first_duels(openings, pr, all_rounds, map_name, utility.player_names(), side)
    if side == "attacker" and not scoped.empty:
        plants = utility.plant_actions(map_name)
        if not plants.empty:
            plants = plants[plants.team_id.astype(str) == str(team_id)]
        scoped = utility.add_plants(scoped, utility.round_plants(plants, map_name))
    elif side == "defender" and not scoped.empty:
        samples = utility.defender_samples(map_name)
        samples = (samples[(samples.team_id.astype(str) == str(team_id))
                           & samples.series_id.astype(str).isin({str(s) for s in series})]
                   if not samples.empty else samples)
        if not samples.empty:
            samples = samples.copy()
            samples["zone"] = [utility.zone(maps.callout(map_name, x, y)) for x, y in zip(samples.x, samples.y)]
            keys = ["series_id", "game_id", "round", "team_id"]
            form = (samples.groupby(keys).zone.apply(lambda z: utility.formation_string(z.tolist()))
                    .rename("formation").reset_index())
            most = (samples.groupby(keys).zone.apply(lambda z: utility.most_site(z.tolist()))
                    .rename("most_site").reset_index())
            scoped = scoped.merge(form, on=keys, how="left").merge(most, on=keys, how="left")
    return duels, utility.pistol_sequence(scoped)


def _team_anti_strat_sections(map_name: str, side: str, pr: pd.DataFrame, league_pr: pd.DataFrame,
                              *, team_id: str | None = None, series: set[str] | None = None,
                              roster: bool = False) -> tuple[dict | None, dict | None, dict]:
    """Prepare execute, plant-outcome and ultimate aggregates for this report's scoped rounds."""
    all_rounds = utility.team_rounds(map_name)
    if roster:
        identity = [key for key in ("series_id", "game_id", "round", "team_id", "side")
                    if key in pr.columns and key in all_rounds.columns]
        mine = (all_rounds.merge(pr[identity].drop_duplicates(), on=identity, how="inner")
                if identity and not all_rounds.empty else all_rounds.iloc[0:0].copy())
    else:
        mine = all_rounds.copy()
        if not mine.empty and team_id is not None:
            mine = mine[mine.team_id.astype(str) == str(team_id)]
        if not mine.empty and series is not None:
            mine = mine[mine.series_id.astype(str).isin({str(value) for value in series})]

    league_players = utility.round_context(league_pr, map_name)
    if not league_players.empty and "side" in league_players:
        league_players = league_players[league_players.side == side]
    league_context = league_players.copy()
    league_identity = [key for key in ("series_id", "game_id", "round", "team_id", "side")
                       if key in league_context.columns]
    if league_identity:
        league_context = league_context.drop_duplicates(league_identity)

    event_casts = utility.all_casts(map_name, side)
    recorded_agents = (set(event_casts.loc[event_casts.slot.astype(str).str.upper() == "ULTIMATE", "agent"].astype(str))
                       if not event_casts.empty and {"slot", "agent"}.issubset(event_casts.columns) else set())

    def casts_for(rows: pd.DataFrame) -> pd.DataFrame:
        join = [key for key in ("series_id", "game_id", "round", "player_id")
                if key in rows.columns and key in event_casts.columns]
        return (event_casts.merge(rows[join].drop_duplicates(), on=join, how="inner")
                if join and not event_casts.empty else event_casts.iloc[0:0].copy())

    plants = utility.plant_actions(map_name)
    kills = utility.round_kills(map_name)
    defuses = utility.defuse_actions(map_name)
    own_rounds = mine[mine.side == side] if not mine.empty and "side" in mine else mine
    own_casts = casts_for(pr)
    own_plants = plants
    if not own_plants.empty and team_id is not None:
        own_plants = own_plants[own_plants.team_id.astype(str) == str(team_id)]
    if series is not None and not own_plants.empty:
        own_plants = own_plants[own_plants.series_id.astype(str).isin({str(value) for value in series})]

    execute_data = None
    if side == "attacker" and not roster:
        league_casts = casts_for(league_pr)
        execute_data = utility.executes(own_plants, own_casts, own_rounds, map_name,
                                        plants, league_casts, league_players)

    post_data = None
    if side == "defender" or not roster:
        post_data = utility.post_plant(own_rounds, plants, kills, map_name, side, defuses, league_context)
    ultimate_data = utility.ultimates(own_casts, pr, plants, map_name, utility.player_names(), side,
                                      recorded_agents)
    if post_data is not None:
        # Both teams' positions: they tell a round with nobody alive from a round that was not recorded.
        position_data = utility.plant_positions(map_name)
        if side == "attacker" and not roster:
            measured = utility.after_plant(position_data, own_plants, own_rounds, map_name)
            by_site = {row["zone"]: row for row in measured["sites"]}
            for site in post_data.get("sites", []):
                if site["zone"] in by_site:
                    site["after"] = by_site[site["zone"]]
        elif side == "defender":
            measured = utility.retake_setup(position_data, plants, own_rounds, map_name, kills)
            by_site = {row["zone"]: row for row in measured["sites"]}
            for site in post_data.get("sites", []):
                if site["zone"] in by_site:
                    site["retake_setup"] = by_site[site["zone"]]
        else:
            measured = None
        if measured is not None:
            post_data["position_map"] = {
                "callouts": measured["map"], "measured": measured["map_measured"],
                "missing": measured["map_missing"], "plants": measured["map_plants"],
            }
    return execute_data, post_data, ultimate_data


def _agents(pr: pd.DataFrame, own: list[Spot]) -> list[dict]:
    names = utility.player_names()
    out = []
    for agent in dict.fromkeys(s.agent for s in own):
        g = pr[pr.agent == agent]
        who = g.player_id.value_counts()
        out.append({"agent": agent, "rounds": _rounds(g), "series": g.series_id.nunique(),
                    "players": " / ".join(str(names.get(p, p)) for p in who.index[:2])})
    return out


def _roster_coverage(ids: list[str], names: dict[str, str], pr: pd.DataFrame, map_name: str,
                     side: str, selected_agents: list[str] | None) -> str:
    covered, missing, used_agents = [], [], set()
    for player_id in ids:
        rows = pr[pr.player_id.astype(str) == str(player_id)] if "player_id" in pr else pr.iloc[0:0]
        player_name = str(names.get(player_id, player_id))
        agents = sorted(set(rows.agent.astype(str)) - {""}, key=str.casefold) if not rows.empty else []
        if selected_agents:  # the report covers only the chosen agents
            chosen = {agent.strip().casefold() for agent in selected_agents}
            agents = [agent for agent in agents if agent.casefold() in chosen]
        if agents:
            covered.append(f"{player_name} ({', '.join(agent.title() for agent in agents)})")
            used_agents.update(agent.casefold() for agent in agents)
        else:
            missing.append(player_name)
    only = " with the agents set above" if selected_agents else ""
    line = (f"History on {map_name.title()} {utility.SIDES[side]}{only} for {len(covered)} of {len(ids)} players: "
            + (", ".join(covered) if covered else "none"))
    if missing:
        no_history = " and ".join(missing)
        candidates = [agent.strip().lower() for agent in (selected_agents or [])
                      if agent.strip().lower() not in used_agents]
        named = [agent.title() for agent in candidates]
        agents_text = ", ".join(named[:-1]) + " and " + named[-1] if len(named) > 1 else "".join(named)
        hint = f": for {agents_text}, read the grey league set-ups" if candidates else ": read the grey league set-ups"
        line += f". None{' with those agents' if selected_agents else ''} for {no_history}{hint}."
    else:
        line += "."
    return line


def _round_wins_kpi(pr: pd.DataFrame, league_pr: pd.DataFrame, map_name: str, side: str) -> tuple[str, str, str]:
    won, total = utility.rounds_won(pr, map_name)
    league_won, league_total = utility.rounds_won(league_pr, map_name)
    own_rate = won / total if total else 0.0
    league_rate = league_won / league_total if league_total else 0.0
    note = f"{own_rate:.0%}; league {utility.SIDES[side]} here {league_rate:.0%} ({league_won} of {league_total})"
    return f"{won} of {total}", f"{utility.SIDES[side].title()} rounds won", note


def _league_layer(map_name: str, agents: set[str], before: str | None, exclude_team=None, exclude_players=None,
                  side: str = "defender") -> tuple[list[Spot], pd.DataFrame, pd.DataFrame]:
    casts, pr = utility.scope(map_name, before=before, agents=agents, side=side,
                              exclude_team=exclude_team, exclude_players=exclude_players)
    league = shown(utility.spots(casts, pr)) if len(casts) else []
    return league, casts, pr


def _league(map_name: str, agents: set[str], before: str | None, exclude_team=None, exclude_players=None,
            side: str = "defender") -> list[Spot]:
    return _league_layer(map_name, agents, before, exclude_team, exclude_players, side)[0]


def _evidence(pr: pd.DataFrame, casts: pd.DataFrame, extra: list[str], side: str = "defender") -> list[str]:
    """What this page rests on: the matches in scope (the method itself is in method_notes)."""
    word = utility.SIDES[side]
    return extra + [
        f"{pr.series_id.nunique()} series, {_rounds(pr)} {word} rounds and {len(casts)} placeable-utility casts, {_span(pr)}.",
    ]


def method_notes(word: str = "defense or attack") -> list[str]:
    """How every report is made, the same for all of them; shown on the hosted method page, and inline in a report
    built on its own."""
    return [
        f"A set-up groups casts of one ability within {SPOT_RADIUS // 100} m of each other. It is listed when used in at least "
        f"{MIN_SHARE:.0%} of the {word} rounds in which that agent was played; at most {PER_AGENT} per agent and layer.",
        "League reference: the same method on every other team's matches with the same agents. A coloured set-up is "
        f"marked Their own only when no shown reference set-up of the same ability lies within {2 * SPOT_RADIUS // 100} m "
        f"(for Toxic Screen, within {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG} degrees of aim) "
        f"and fewer than {utility.OWN_MAX_LEAGUE:.0%} of league rounds with that agent used the ability within that distance; "
        "otherwise it is Standard. A matched Standard uses the league callout for its label, but the marker stays at "
        "the team's cast spot. For the defense headline, a throw with inconsistent aim is chosen only when no "
        "established own set-up has consistent aim or a non-thrown ability.",
        "Set-up circles mark where a placed ability was cast. For Razorvine, Nanoswarm, Cyber Cage, Barrier Mesh, "
        "Spycam and Chokehold, GRID records the thrower's position and view direction, not the landing point; a consistent "
        "aim is drawn as an arrow. When a placed throw has no consistent aim, the report describes its cast spot "
        "and says where it lands varies, rather than implying it sits at the thrower's position.",
        f"Defense formations use each defender's closest position sample to {utility.FORMATION_T}s after the buy phase, "
        f"within {utility.FORMATION_WINDOW}s on either side. Rotations compare that sample with the closest sample to "
        f"{utility.ROTATION_T}s, and count only changes from one of A/B/C to another; Mid and other zones do not count. "
        "Both sample times are after the buy phase, not from the game-start event.",
        f"Buy type uses the team's mean loadout at freeze-end: pistol on rounds {utility.PISTOL_ROUNDS[0]} and "
        f"{utility.PISTOL_ROUNDS[1]} (overtime rounds are classified by loadout); otherwise eco below {utility.BUY_ECO}, force below {utility.BUY_FULL}, and full at or above "
        f"{utility.BUY_FULL}. The loadout counts weapons and shields kept from the round before, so a pistol winner "
        "can pass that value in round 2 without a full buy.",
        "Percentages are rounded one by one, so the parts of a whole can add up to 99% or 101%.",
        f"Attack plant zones use the planter's measured position. A set-up points to a site only when its rounds and the "
        f"agent's rounds without it both number {utility.TELL_MIN_ROUNDS} or more and that site's plant share differs by "
        f"{utility.TELL_MIN_DIFF * 100:.0f} points or more; otherwise it shows no clear tell. Plant times are measured from "
        "the end of the buy phase; site-hit counts follow the Buy filter.",
        f"Site calls read every attack round, no-plant rounds included: given a signal ({'+ or '.join(str(n) for n in utility.SIGNAL_COUNTS)}+ "
        f"attackers in one site zone at 0:10, 0:20 or 0:30, a sample at least {utility.SIGNAL_SAMPLE_GAP} s before the "
        f"plant; or one agent's ability cast from a site zone in the first {utility.SIGNAL_CAST_WINDOW} s, at least "
        f"{utility.SIGNAL_CAST_GAP} s before the plant), which site followed. A call needs {utility.CALL_MIN_ROUNDS}+ "
        f"rounds, its site in {utility.CALL_MIN_SHARE:.0%}+ of them and {utility.CALL_MIN_LIFT * 100:.0f} points above "
        f"all the team's rounds. The expected share adds the league's share for the same signal as {utility.CALL_PRIOR} "
        "rounds: (site plants with the signal + 20 x league share) / (rounds with the signal + 20).",
        f"First duels are the first kill of each round (ties use stored event order); player rows need at least "
        f"{utility.OPENING_MIN} duels. League timing is first kills by other teams on this map and side.",
        f"Pistol rounds are rounds {utility.PISTOL_ROUNDS[0]} and {utility.PISTOL_ROUNDS[1]}; defense pistol formations "
        f"use the 0:{utility.FORMATION_T:02d} sample and are listed only when repeated. Otherwise the most-defended "
        "site is summarized, including ties. Follow-up buys and round results cover the next two rounds after each pistol.",
        f"Operator: rounds where a player held it at the end of the buy phase. The league reference is the median main-holder "
        f"share among other teams with at least {utility.OP_TEAM_MIN_ROUNDS} rounds on this map and side; the count above "
        "the subject's threshold uses that same set of teams. An angle is the named location of the "
        "shooter and of the victim, both read at the kill, kept with at least "
        f"{utility.OP_ANGLE_KILLS} kills in 2 or more rounds; the map draws it between the two named locations. "
        "An opening kill is the first kill of the round; times run from the end of the buy phase.",
        "Counter ideas are written per ability and side, checked against public descriptions of each ability, then "
        "placed with the set-up's location, timing and count. They are suggestions, not tested plays.",
        "Floor plan drawn from where players stood in these matches; location names from the community callout list. "
        "No game art is used.",
    ]


def _lead(subject: str, map_name: str, items: list[Item], side: str = "defender",
          agent_series: dict[str, int] | None = None) -> tuple[str, str]:
    """The one thing to prepare for, then why it matters: is it their own habit or the league's."""
    mine = [it for it in items if it.layer != "league"]
    if not mine:
        return "No placeable utility set-up reached the threshold.", ""
    rank = _rank_item
    own = [it for it in mine if it.layer == "own"]
    pool = _lead_pool(mine, side)
    top = max(pool, key=rank)
    s = top.spot
    band, frac = s.timing
    word = utility.SIDES[side]
    place = _spot_place_text(_display_spot(top), top.layer, top.league_rate)
    at = place if s.ability in utility.THROWN_PLACED else f"at {place}"
    own_lead = top.layer == "own"
    has_inline_rate = s.ability in utility.THROWN_PLACED and s.aim is None
    marks = ([_league_rate_phrase(top)] if top.league_rate is not None and not has_inline_rate else []) + (
        [f"{s.series} series, thin evidence"] if s.series < THIN_SERIES else [])
    rate = f" ({'; '.join(marks)})" if marks else ""
    label = f"Their own: expect {s.agent.title()}'s {s.label} {at}" if own_lead else (
        f"Expect {s.agent.title()}'s {s.label} {at}")
    lead = (f"{label}: {subject} set it in {s.rounds} of {s.of_rounds} {word} rounds with {s.agent.title()} "
            f"on {map_name.title()}{rate}, {frac:.0%} of casts {PHRASE[band]}.")
    count = (f"{len(own)} of their {len(mine)} set-ups {'is' if len(own) == 1 else 'are'} their own."
             if len(mine) > 1 else "")
    if top.layer == "own":
        rate_note = f" ({_league_rate_phrase(top)})" if top.league_rate is not None else ""
        if has_inline_rate:
            note = (f"Other teams rarely throw it from that spot: {top.rate_count} of {top.rate_total} league "
                    f"rounds with {s.agent.title()}." if top.rate_total else "Other teams rarely throw it from that spot.")
        else:
            note = f"Other teams rarely set it there{rate_note}, so general preparation would miss it."
        if count:
            note += " " + count
    elif own:
        o = _strongest_own(own)
        rate_note = f", {_league_rate_phrase(o)}" if o.league_rate is not None else ""
        own_location = _spot_place_text(_display_spot(o), o.layer, o.league_rate)
        own_at = own_location if o.spot.ability in utility.THROWN_PLACED else f"at {own_location}"
        thin = f" ({o.spot.series} series, thin evidence)" if o.spot.series < THIN_SERIES else ""
        note = (f"{s.agent.title()}'s {s.label} is a league standard. Their strongest own set-up: {o.spot.label} "
                f"({o.spot.agent.title()}) {own_at}, {o.spot.rounds} of {o.spot.of_rounds} rounds{rate_note}{thin}. {count}")
    else:
        note = f"{s.agent.title()}'s {s.label} is a league standard" + (
            ", and so is everything else they set: prepare the usual answers." if len(mine) > 1 else
            ": prepare the usual answer.")
    outcome = _overall_outcome(s.outcome)
    if outcome is not None and outcome[1] >= utility.OUTCOME_MIN and outcome[3] >= utility.OUTCOME_MIN:
        # Right after the headline set-up, so it cannot be read as the outcome of another one.
        note = (f"With {s.agent.title()}'s {s.label} they won {outcome[0]} of {outcome[1]} rounds, "
                f"{outcome[2]} of {outcome[3]} without it. " + note)
    most_used = max(mine, key=lambda it: (it.spot.rounds, it.spot.share))
    if most_used.layer == "standard" and most_used is not top:
        standard_rate = f", {_league_rate_phrase(most_used)}" if most_used.league_rate is not None else ""
        standard_location = _spot_place_text(_display_spot(most_used), most_used.layer, most_used.league_rate)
        standard_at = (standard_location if most_used.spot.ability in utility.THROWN_PLACED
                       else f"at {standard_location}")
        note += (f" Their most used set-up is a league standard: {most_used.spot.agent.title()}'s "
                 f"{most_used.spot.label} {standard_at}, {most_used.spot.rounds} of {most_used.spot.of_rounds} "
                 f"rounds{standard_rate}.")
    return lead, note.strip()


def _rank_item(item: Item) -> tuple[float, int]:
    """Rank set-ups by the lower end of the 95% interval, then by rounds."""
    return evaluate.wilson(item.spot.rounds, item.spot.of_rounds)[0], item.spot.rounds


def _strongest_own(own: list[Item]) -> Item:
    """The own set-up to name when none leads: one seen in a single series comes after any that came back."""
    return max(own, key=lambda item: (item.spot.series > 1, *_rank_item(item)))


def _lead_pool(items: list[Item], side: str) -> list[Item]:
    mine = [item for item in items if item.layer != "league"]
    own = [item for item in mine if item.layer == "own"]
    established = [item for item in own if item.spot.series >= THIN_SERIES]
    pool = established or mine
    if side == "defender" and established:
        readable = [item for item in established
                    if item.spot.ability not in utility.THROWN_PLACED or item.spot.aim is not None]
        if readable:
            pool = readable
    return pool


def _plan_own(items: list[Item], side: str) -> Item | None:
    mine = [item for item in items if item.layer != "league"]
    own = [item for item in mine if item.layer == "own"]
    if not own:
        return None
    headline = max(_lead_pool(mine, side), key=_rank_item)
    return headline if headline.layer == "own" else _strongest_own(own)


def _plan_retake(sites: list[dict]) -> dict | None:
    """The site furthest from the league, among sites with enough plants to compare; else the most planted one."""
    measured = [site for site in sites if site.get("retake_plants", site.get("plants"))
                and site.get("league", {}).get("total")]
    if not measured:
        return None
    count = lambda site: site.get("retake_plants", site["plants"])
    enough = [site for site in measured if count(site) >= utility.OUTCOME_MIN]
    if not enough:
        return max(measured, key=count)
    return max(enough, key=lambda site: abs(site["won"] / count(site) - site["league"]["share"]))


def game_plan(r: Report) -> list[dict[str, str]]:
    """The points to prepare first, by a fixed rule per side. Every figure is one the linked section shows."""
    plan: list[dict[str, str]] = []
    roster = r.kicker.startswith("New roster")
    side_word = utility.SIDES[r.side]
    who, their = ("We", "our") if r.self_scout else ("They", "their")

    def add(text: str, anchor: str, title: str, also: list[tuple[str, str]] | None = None) -> None:
        line = {"tag": f"G{len(plan) + 1}", "text": text, "anchor": anchor, "title": title}
        if also:  # a line that joins two sections links to both
            line["also"] = also
        plan.append(line)

    def site_results(sites: list[dict]) -> None:
        ordered = sorted(sites, key=lambda site: -site["plants"])
        parts = [f"{site['won']} of {site['plants']} " + ("elsewhere" if site["zone"] == "other" else f"at {site['zone']}")
                 for site in ordered]
        parts[0] = parts[0].replace(" at ", " rounds with a plant at ", 1).replace(" elsewhere", " rounds with a plant elsewhere", 1)
        without = r.site_hits.get("without") or {}
        rest = f"; {without['won']} of {without['rounds']} without a plant" if without.get("rounds") else ""
        add(f"{who} won {', '.join(parts)}{rest}.", "sitehits", "Where they hit")

    def calls_and_execute(site: dict | None) -> None:
        """The best position call, the best utility call, then the execute's two most frequent pairs."""
        calls = (getattr(r, "site_calls", None) or {}).get("calls", [])
        texts = []
        for kind in ("position", "utility"):
            best = max((c for c in calls if c["kind"] == kind),
                       key=lambda c: (c["expected"], c["rounds"], c["signal"]), default=None)
            if best is not None:
                texts.append(f"{_signal_label(best)}: {best['zone']} plant in {best['k']} of {best['rounds']} rounds "
                             f"({best['k'] / best['rounds']:.0%}), expect about {best['expected']:.0%}")
        pairs = (sorted(site.get("pairs", []),
                        key=lambda pair: (-pair["count"], -pair["median_before"], pair["agent"], pair["ability"]))[:2]
                 if site else [])
        named = [f"{pair['agent'].title()} {_ability_text(pair['ability'])} from {pair['callout']} in {pair['count']} of "
                 f"{site['plants']}, {utility.clock(pair['median_before'])} before the plant"
                 + (f" (league {pair['league']['share']:.0%})" if pair["league"]["total"] else "") for pair in pairs]
        execute_text = (f"On {site['zone']} hits: " + "; ".join(named) + ".") if named else ""
        if texts:
            lead = "Opponents can see these signals before our hit: " if r.self_scout else "Site calls: "
            add(lead + "; ".join(texts) + "." + (" " + execute_text if execute_text else ""),
                "sitecalls", "What follows: signals and the site",
                [("executes", "How they hit each site")] if execute_text else None)
        elif execute_text:
            add(execute_text, "executes", "How they hit each site")

    def own_setup() -> None:
        if all(item.layer == "league" for item in r.items):
            return
        item = _plan_own(r.items, r.side)
        if item is None:
            add(f"Everything {who.lower()} set is a league standard.", "setups", "Set-ups by agent")
            return
        spot = item.spot
        place = _spot_place_text(_display_spot(item), item.layer, item.league_rate)
        thrown = spot.ability in utility.THROWN_PLACED
        rate = (f"; league here {item.league_rate:.0%}"
                if item.league_rate is not None and not (thrown and spot.aim is None) else "")
        thin = f"; {spot.series} series, thin evidence" if spot.series < THIN_SERIES else ""
        add(f"{their.title()} own set-up: {spot.agent.title()}'s {spot.label} {place if thrown else 'at ' + place}; "
            f"{spot.rounds} of {spot.of_rounds} {side_word} rounds with {spot.agent.title()} ({spot.share:.0%}{rate}{thin}).",
            "setups", "Set-ups by agent")

    def first_duels() -> None:
        players = (r.duels or {}).get("players", [])
        if players:
            player = max(players, key=lambda value: value["duels"])
            calls = f"; first kills most often at {', '.join(player['kill_calls'])}" if player["kill_calls"] else ""
            add(f"Most first duels: {player['name']}, won {player['won_duels']} of {player['duels']}, "
                f"median {utility.clock(player['t_med'])}{calls}.", "firstduels", "First duels")

    def pistol() -> None:
        data = r.pistol or {}
        if data.get("rounds"):
            _, top = _pistol_plant_text(data)
            where = f"; {top}" if top else ""
            add(f"{who} won {data['won']} of {data['rounds']} pistol rounds on this side{where}.",
                "pistols", "Pistol and the two rounds after")

    def pistol_formation() -> bool:
        data = r.pistol or {}
        total = int(data.get("rounds", 0))
        if r.side != "defender" or not total:
            return False
        qualifying = [(count, name) for name, count in data.get("formations", {}).items()
                      if count >= utility.PISTOL_FORM_MIN_ROUNDS and count / total >= utility.PISTOL_FORM_MIN_SHARE]
        if not qualifying:
            return False
        count, name = max(qualifying, key=lambda row: (row[0], row[1]))
        add(f"Pistol: {name} in {count} of {total} defense pistols; won {data['won']} of {total}.",
            "pistols", "Pistol and the two rounds after")
        return True

    def operator() -> None:
        op = r.op
        if op is None or not op.holders or not op.team_shares:
            return
        holder = op.holders[0]
        median = float(np.median(op.team_shares))
        if holder["op_rounds"] < utility.OUTCOME_MIN or holder["op_rounds"] / holder["rounds"] <= median:
            return
        full_buys = _op_full_buy_text(holder)
        add(f"{holder['name']} holds the Operator in {holder['op_rounds']} of {holder['rounds']} rounds "
            f"({holder['op_rounds'] / holder['rounds']:.0%})"
            + (f", {full_buys}" if full_buys else "")
            + f"; other teams' main Operator player: median {median:.0%}.",
            "operator", f"Operator on {side_word}")

    def top_ultimate() -> None:
        rows = (r.ultimates or {}).get("rows", [])
        if rows:
            row = max(rows, key=lambda value: value["rounds"])
            zones = ", ".join(f"{zone}: {count} of {row['rounds']}" for zone, count in row["zones"].items())
            after = f"after {their} plant" if r.side == "attacker" else "after the plant, during the retake"
            add(f"Most used ultimate: {row['player']}'s {_ability_text(row['ability'])}, {row['rounds']} of {row['of_rounds']} "
                f"{side_word} rounds ({row['share']:.0%}), median {_ultimate_time(row['t_med'])}"
                + (f"; {zones}" if zones else "") + f"; {row['after_plant']} of {row['rounds']} {after}.",
                "ultimates", "Ultimates")

    if r.side == "attacker" and not roster:
        sites = (r.site_hits or {}).get("sites", [])
        if sites:
            main = max(sites, key=lambda value: value["plants"])
            site_results(sites)
            hit = next((site for site in (r.executes or {}).get("sites", []) if site["zone"] == main["zone"]), None)
            calls_and_execute(hit)
            if main.get("after"):
                add(_afterplant_text({**main["after"], "callouts": main["after"].get("callouts", [])[:2]}),
                    "sitehits", "Where they hit")
        first_duels()
        pistol()
        operator()
    elif r.side == "attacker":
        own_setup()
        top_ultimate()
        operator()
    elif roster:
        own_setup()
        top_ultimate()
    else:
        formation = r.formation or {}
        total, stand = formation.get("total", 0), f"Where the five stand at 0:{utility.FORMATION_T:02d}"
        if total and formation.get("top"):
            top, stacked = formation["top"][0], formation["stacked"]
            add(f"Most frequent formation: {top['formation']} in {top['rounds']} of {total} defense rounds "
                f"({top['share']:.0%}); {_stack_text(stacked, total)}.", "formations", stand)
        moves = formation.get("rotations") or {}
        if moves.get("total"):
            add(f"A defender changed site between 0:{utility.FORMATION_T:02d} and 0:{utility.ROTATION_T:02d} in "
                f"{moves['rounds']} of {moves['total']} rounds; "
                f"{_rotation_moves(moves['moves'], moves['rounds'])}.", "formations", stand)
        site = _plan_retake((r.post_plant or {}).get("sites", []))
        if site:
            league = site["league"]
            retake_plants = site.get("retake_plants", site["plants"])
            add(f"{their.title()} {site['zone']} retake: won {site['won']} of {retake_plants}, "
                f"{_rate_relation(site['won'] / retake_plants, league['share'])} the league's {league['share']:.0%} "
                f"({league['won']} of {league['total']}).", "retakes", "Retakes by site")
        own_setup()
        first_duels()
        if not pistol_formation():
            top_ultimate()
    return plan


def _league_rounds(map_name: str, side: str, before: str | None, exclude_team=None,
                   exclude_players=None) -> pd.DataFrame:
    pr = habits.player_rounds()
    pr = pr[(pr["map"] == map_name) & (pr.side == side) & (pr.agent != "")]
    if before:
        pr = pr[pr.series_id.map(utility.series_dates()) < before]
    if exclude_team is not None and "team_id" in pr:
        pr = pr[pr.team_id.astype(str) != str(exclude_team)]
    if exclude_players and "player_id" in pr:
        excluded = {str(player) for player in exclude_players}
        pr = pr[~pr.player_id.astype(str).isin(excluded)]
    return pr


def team_report(team: str, map_name: str, before: str | None = None, after: str | None = None,
                period: str = "from their matches on record", side: str = "defender", self_scout: bool = False) -> Report:
    teams = utility.team_names()
    team_id = _resolve(teams, team, "team")
    word = utility.SIDES[side]
    casts, pr = utility.scope(map_name, team_id=team_id, before=before, after=after, side=side)
    if side == "attacker" and len(pr):
        plants = utility.plant_actions(map_name)
        if not plants.empty:
            plants = plants[plants.team_id.astype(str) == str(team_id)]
        pr = utility.add_plants(pr, utility.round_plants(plants, map_name))
    own = shown(utility.spots(casts, pr))
    own_lineups = (utility.shown_lineups(utility.lineups(utility.thrown_scope(map_name, pr, side), pr))
                   if len(pr) else [])
    league, league_casts, league_pr = _league_layer(
        map_name, {s.agent for s in own}, before, exclude_team=team_id, side=side)
    league_round_pr = _league_rounds(map_name, side, before, exclude_team=team_id)
    items = _items(own, league, league_casts, league_pr)
    agent_stats = _agents(pr, own)
    name = teams[team_id]
    lead, note = _lead(name, map_name, items, side, {a["agent"]: a["series"] for a in agent_stats})
    if self_scout and lead:
        if lead.startswith("Their own: expect "):
            lead = "Opponents can expect " + lead[len("Their own: expect "):]
        elif lead.startswith("Expect "):
            lead = "Opponents can expect " + lead[len("Expect "):]
        note = ("Self-scouting: this is what an opponent's analyst reads from our matches. The higher the share, the "
                "more predictable we are; the lines under each set-up are what an opponent may try. "
                + _own_voice(note)).strip()
    n_own = sum(it.layer == "own" for it in items)
    formation_data, site_hit_data = _team_tactical_sections(map_name, team_id, side, set(pr.series_id.astype(str)))
    duel_data, pistol_data = _team_review_sections(map_name, team_id, side, set(pr.series_id.astype(str)), pr)
    execute_data, post_plant_data, ultimate_data = _team_anti_strat_sections(
        map_name, side, pr, league_round_pr, team_id=team_id, series=set(pr.series_id.astype(str)))
    if site_hit_data is not None and side == "attacker" and post_plant_data is not None:
        after_by_site = {row["zone"]: row.get("after") for row in post_plant_data.get("sites", [])}
        for site in site_hit_data.get("sites", []):
            if after_by_site.get(site["zone"]) is not None:
                site["after"] = after_by_site[site["zone"]]
    site_call_data = None
    if side == "attacker":
        setup_head = lead
        lead, _ = _attack_lead(name, map_name, site_hit_data or {}, self_scout)
        note = (setup_head + (" " + note if note else "")).strip()
        if self_scout:
            note = _own_voice(note)
        site_call_data = _team_site_calls(map_name, team_id, set(pr.series_id.astype(str)), pr, league_round_pr)
    return Report(
        kicker="Self-scouting" if self_scout else "Opponent scouting", title=name, self_scout=self_scout,
        subtitle=f"{map_name.title()}, {word} side. Placeable utility, repeated lineups and Operator {period}, {_span(pr)}.",
        map_name=map_name, items=items, agents=agent_stats, side=side,
        lineups=own_lineups,
        buy_counts=_buy_counts(pr, map_name),
        formation=formation_data, site_hits=site_hit_data, duels=duel_data, pistol=pistol_data,
        executes=execute_data, post_plant=post_plant_data, ultimates=ultimate_data, site_calls=site_call_data,
        op=utility.operator_profile(utility.round_context(pr, map_name), map_name, side, league_round_pr),
        kpis=[(str(_rounds(pr)), f"{word.title()} rounds", f"{pr.series_id.nunique()} series"),
              _round_wins_kpi(pr, league_round_pr, map_name, side),
              (str(sum(it.layer != 'league' for it in items)), "Set-ups listed", "used in 15%+ of rounds"),
              (str(n_own), "Their own", f"no shown standard within {2 * SPOT_RADIUS // 100} m (Toxic Screen: {utility.WALL_SAME_M} m and {utility.WALL_SAME_DEG}° aim); league rate here under {utility.OWN_MAX_LEAGUE:.0%}"),
              (_latest_match(pr), "Latest match", LATEST_NOTE)],
        lead=lead, lead_note=note, trust=_trust(roster=False, side=side), evidence=_evidence(pr, casts, [], side),
    )


def roster_report(players: list[str], map_name: str, before: str, check_team: str | None = None,
                  agents: list[str] | None = None, side: str = "defender") -> Report:
    pn = utility.player_names()
    ids = [_resolve(pn, p, "player") for p in players]
    word = utility.SIDES[side]
    casts, pr = utility.scope(map_name, players=ids, before=before, side=side)
    if agents:
        agents = [a.strip().lower() for a in agents]
    own = shown(utility.spots(casts, pr))
    own_lineups = utility.lineups(utility.thrown_scope(map_name, pr, side), pr) if len(pr) else []
    if agents:  # agents seen in their first match: keep the players' set-ups and the standards for those agents
        own = [x for x in own if x.agent in agents]
        own_lineups = [ln for ln in own_lineups if ln.agent in agents]
    own_lineups = utility.shown_lineups(own_lineups)
    league, league_casts, league_pr = _league_layer(
        map_name, set(agents) if agents else {x.agent for x in own}, before, exclude_players=ids, side=side)
    items = _items(own, league, league_casts, league_pr)
    league_round_pr = _league_rounds(map_name, side, before, exclude_players=ids)
    teams = utility.team_names()
    came_from = pr.groupby("team_id").series_id.nunique().sort_values(ascending=False)
    roster = ", ".join(str(pn.get(i, i)) for i in ids)
    agent_stats = _agents(pr, own)
    coverage = _roster_coverage(ids, pn, pr, map_name, side, agents)
    lead, note = _lead("these players", map_name, items, side, {a["agent"]: a["series"] for a in agent_stats})
    execute_data, post_plant_data, ultimate_data = _team_anti_strat_sections(
        map_name, side, pr, league_round_pr, roster=True)
    if agents:  # only the agents this roster will play
        ultimate_data = {**ultimate_data,
                         "rows": [row for row in ultimate_data["rows"] if row["agent"] in agents],
                         "missing": [row for row in ultimate_data["missing"] if row["agent"] in agents]}
    n_own = sum(it.layer == "own" for it in items)
    report = Report(
        kicker="New roster scouting", title=roster,
        subtitle=(f"{map_name.title()}, {word} side. Built only from each player's history before {_fmt(before)}, "
                  "on their previous teams."
                  + (f" Agents set to {', '.join(x.title() for x in agents)}." if agents else "")),
        map_name=map_name, items=items, agents=agent_stats, side=side,
        lineups=own_lineups,
        buy_counts=_buy_counts(pr, map_name),
        executes=execute_data, post_plant=post_plant_data, ultimates=ultimate_data,
        op=utility.operator_profile(utility.round_context(pr, map_name), map_name, side, league_round_pr),
        kpis=[(str(_rounds(pr)), f"{word.title()} rounds on record", f"{pr.series_id.nunique()} series"),
              _round_wins_kpi(pr, league_round_pr, map_name, side),
              (str(sum(it.layer != 'league' for it in items)), "Set-ups from their history", "used in 15%+ of rounds"),
              (str(n_own), "Their own", f"no shown standard within {2 * SPOT_RADIUS // 100} m; league rate here under {utility.OWN_MAX_LEAGUE:.0%}"),
              (str(len(came_from)), "Previous teams", _teams_figure([str(teams.get(t, t)) for t in came_from.index]))],
        lead=lead, lead_note=note, coverage=coverage,
        trust=_trust(roster=True, agents_known=bool(agents), side=side),
        evidence=_evidence(pr, casts, [
            _teams_evidence([(str(teams.get(t, t)), int(n)) for t, n in came_from.items()], pr.series_id.nunique(),
                            before)], side),
    )
    try:
        b = evaluate.badges()["H5 Operator at end of buy phase"]
        if b["badge"] == "not_personal":
            report.op_note = ("From the players' history, so read it as context: in the held-out evaluation of 2026 moves, "
                              "who holds the Operator was set mostly by role and map rather than by the player. "
                              "Check who holds it in their first match.")
    except (FileNotFoundError, KeyError):
        pass
    if agents and report.op is not None and report.op.holders:
        report.op_note = f"{OP_ALL_AGENTS} {report.op_note or ''}".strip()
    if check_team:
        team_id = _resolve(teams, check_team, "team")
        a_casts, a_pr = utility.scope(map_name, team_id=team_id, after=before, side=side)
        actual_all = utility.spots(a_casts, a_pr, min_rounds=2)
        actual = shown(actual_all)
        mine = [it.spot for it in items if it.layer != "league"]
        ref = [it.spot for it in items if it.layer == "league"]
        found_own = sum(any(_same_setup(a, p) for p in mine) for a in actual)
        found_any = sum(any(_same_setup(a, p) for p in mine + ref) for a in actual)
        played = {s.agent for s in actual}
        p_played = [s for s in mine if s.agent in played]
        used = sum(any(_same_setup(p, a) for a in actual_all) for p in p_played)  # as in the backtest
        name = teams[team_id]
        report.check = {
            "title": f"Checked against what {name} then did",
            "cards": [
                (f"{found_own} of {len(actual)}", "main set-ups were in their history",
                 f"{name} then played {a_pr.series_id.nunique()} series on {map_name.title()} ({_rounds(a_pr)} {word} rounds, "
                 f"{_span(a_pr)}) with " + ", ".join(sorted(x.title() for x in played)) + "."),
                (f"{found_any} of {len(actual)}", "with the league reference added",
                 "Main set-ups that appear in this report, coloured or grey "
                 "(same ability, within 6 m; Viper's wall: 15 m and 20 degrees of aim)."),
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
    ap.add_argument("--side", choices=["defense", "attack"], default="defense")
    ap.add_argument("--agents", help="roster mode: comma-separated agents the roster plays on this map, e.g. from its "
                                     "first match; without it the report covers every agent the players played")
    a = ap.parse_args()
    side = {"defense": "defender", "attack": "attacker"}[a.side]
    if a.players:
        before = a.before or date.today().isoformat()
        report = roster_report(a.players.split(","), a.map, before, a.check_team,
                               a.agents.split(",") if a.agents else None, side=side)
        stem = f"roster_{a.map}_{before}" + ("_agents" if a.agents else "")
    elif a.team:
        report = team_report(a.team, a.map, a.before, a.after, side=side)
        stem = f"{a.team.lower().replace(' ', '_')}_{a.map}"
    else:
        raise SystemExit("Give --team or --players")
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{stem}{'_attack' if side == 'attacker' else ''}.html"
    out.write_text(render(report), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
