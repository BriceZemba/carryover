"""Opponent scouting report: placeable utility on defense, drawn on a floor plan made from positions.

Two modes:
  team mode    what this team has done together   python -m carryover.scout --team "Cloud9 GC" --map lotus
  roster mode  a new roster, from each player's own history on any team, with trust badges
               python -m carryover.scout --players sarie,yunie,gia,leelee,marceline --map lotus --before 2026-07-13

Roster mode with --check-team compares the report with what that team then actually did
(the dates after --before), so the prediction can be checked against real matches.

Writes a self-contained HTML file (no external assets) under cache/reports/ (git-ignored).
"""

from __future__ import annotations

import argparse
import html
import math
from datetime import date

import numpy as np
import pandas as pd

from . import config, evaluate, maps, utility
from .utility import FAMILIES, SPOT_RADIUS, Spot

REPORTS = config.CACHE_DIR / "reports"
COLORS = {FAMILIES[0]: "#257de0", FAMILIES[1]: "#f47230", FAMILIES[2]: "#00b894"}  # validated, all pairs
MIN_SHARE = 0.15
PER_AGENT = 4  # spots per agent; the report is read agent by agent ("if they play Vyse")
SETUP_HABIT = "H4 defense setup utility zone"


def _uv(map_name: str, x, y):
    u, v = maps.to_minimap(map_name, x, y)
    return np.asarray(u) * maps.GRID, np.asarray(v) * maps.GRID


def _floor_svg(map_name: str) -> tuple[str, tuple[float, float, float, float]]:
    fp = maps.floor_plan(map_name)
    fp = fp[fp.n >= 3]  # a few stray samples are not floor
    level = np.digitize(np.log10(fp.n), [1.0, 2.0])  # 0, 1, 2
    fp = fp.assign(level=level).sort_values(["j", "level", "i"])
    rects = []
    for (j, lev), g in fp.groupby(["j", "level"]):
        i = g.i.to_numpy()
        breaks = np.flatnonzero(np.diff(i) != 1)
        starts = np.r_[i[0], i[breaks + 1]]
        ends = np.r_[i[breaks], i[-1]]
        for a, b in zip(starts, ends):
            rects.append(f'<rect class="f{lev}" x="{a}" y="{j}" width="{b - a + 1}" height="1"/>')
    pad = 6
    box = (fp.i.min() - pad, fp.j.min() - pad, fp.i.max() - fp.i.min() + 2 * pad, fp.j.max() - fp.j.min() + 2 * pad)
    return "".join(rects), box


def _callouts_svg(map_name: str) -> str:
    out = []
    for c in maps.callouts(map_name):
        u, v = _uv(map_name, c["x"], c["y"])
        out.append(f'<text class="co" x="{float(u):.1f}" y="{float(v):.1f}">{html.escape(c["name"])}</text>')
    return "".join(out)


def _spots_svg(map_name: str, spots: list[Spot]) -> str:
    out = []
    for n, s in enumerate(spots, 1):
        color = COLORS[s.family]
        fam = FAMILIES.index(s.family)
        pu, pv = _uv(map_name, s.points[:, 0], s.points[:, 1])
        dots = "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="0.7"/>' for a, b in zip(pu, pv))
        u, v = _uv(map_name, s.x, s.y)
        r = 2.2 + 4.0 * math.sqrt(s.share)
        out.append(
            f'<g class="spot fam{fam}"><title>{n}. {html.escape(s.sentence())}</title>'
            f'<g fill="{color}" opacity="0.35">{dots}</g>'
            f'<circle class="mark" cx="{float(u):.1f}" cy="{float(v):.1f}" r="{r:.1f}" fill="{color}"/>'
            f'<text class="spotnum" x="{float(u) + r + 0.8:.1f}" y="{float(v) + 1.4:.1f}">{n}</text></g>'
        )
    return "".join(out)


def shown(spots: list[Spot]) -> list[Spot]:
    """Spots worth a coach's attention: share above MIN_SHARE, the top PER_AGENT per agent, busiest agent first."""
    keep = [s for s in spots if s.share >= MIN_SHARE]
    weight = {}
    for s in keep:
        weight[s.agent] = max(weight.get(s.agent, 0), s.of_rounds)
    out = []
    for agent in sorted(weight, key=lambda a: -weight[a]):
        out += sorted([s for s in keep if s.agent == agent], key=lambda s: -s.share)[:PER_AGENT]
    return out


def _row(n: int, s: Spot) -> str:
    band, frac = max(s.bands.items(), key=lambda kv: kv[1])
    return (
        f'<tr class="fam{FAMILIES.index(s.family)}"><td class="n"><span class="key" style="background:{COLORS[s.family]}"></span>{n}</td>'
        f"<td>{html.escape(s.label)}<div class='sub'>{html.escape(' / '.join(s.players))}</div></td>"
        f"<td>{html.escape(s.callout)}<div class='sub'>({s.x:.0f}, {s.y:.0f})</div></td>"
        f"<td class='num'>{s.rounds}/{s.of_rounds}<div class='sub'>{s.share:.0%}</div></td>"
        f"<td>{frac:.0%} {html.escape(band)}</td><td class='num'>{s.series}</td></tr>"
    )


def _rows(spots: list[Spot]) -> str:
    out, agent = [], None
    for n, s in enumerate(spots, 1):
        if s.agent != agent:
            agent = s.agent
            out.append(f'<tr class="group"><td colspan="6">If they play {html.escape(agent.title())}: '
                       f"{s.of_rounds} defense rounds on record</td></tr>")
        out.append(_row(n, s))
    return "".join(out)


def headline(subject: str, map_name: str, s: Spot) -> str:
    return (
        f"{subject} most often ({s.share:.0%}) sets {s.agent.title()}'s {s.label} at {s.callout} "
        f"on {map_name.title()}: {s.rounds} of {s.of_rounds} defense rounds, "
        f"{max(s.bands.values()):.0%} {max(s.bands, key=s.bands.get)}."
    )


def render(title: str, subject: str, map_name: str, spots: list[Spot], evidence: list[str],
           badge: dict | None = None, check: list[str] | None = None) -> str:
    floor, (x0, y0, w, h) = _floor_svg(map_name)
    shown_spots = shown(spots)
    legend = "".join(
        f'<label><input type="checkbox" checked data-fam="{i}"><span class="key" style="background:{COLORS[f]}"></span>{f}</label>'
        for i, f in enumerate(FAMILIES)
    )
    rows = _rows(shown_spots)
    top = max(shown_spots, key=lambda s: (s.share, s.rounds)) if shown_spots else None
    lead = headline(subject, map_name, top) if top else "No placeable utility spot reached the threshold."
    badge_note = ""
    if badge:
        badge_note = (
            f'<p class="note"><span class="badge {badge["badge"]}">{html.escape(badge["text"])}</span> '
            f"Measured on {badge['movers']} players who changed teams in 2026, against {badge['stayers']} who stayed: "
            f"after a move, a player's old set-up spots kept {badge['share']:.0%} of the predictive value they have for players who stay.</p>"
        )
    check_html = "".join(f"<li>{html.escape(c)}</li>" for c in check or [])
    check_html = f"<h2>Checked against what happened</h2><ul>{check_html}</ul>" if check else ""
    ev = "".join(f"<li>{html.escape(e)}</li>" for e in evidence)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
.viz-root {{ color-scheme: light; --surface-1:#ffffff; --text-primary:#191919; --text-secondary:#666666;
  --floor-0:#e4e4e4; --floor-1:#cfcfcf; --floor-2:#b8b8b8; --rule:#e3e3e3; }}
body {{ margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); padding:20px 24px; max-width:1240px; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:15px; margin:18px 0 6px; }}
.lead {{ font-size:16px; margin:6px 0 12px; }}
.sub, .co-note, .note, ul {{ color:var(--text-secondary); }} .sub {{ font-size:12px; }}
.wrap {{ display:flex; gap:20px; align-items:flex-start; flex-wrap:wrap; }}
svg {{ width:600px; height:auto; flex:none; }}
.f0 {{ fill:var(--floor-0); }} .f1 {{ fill:var(--floor-1); }} .f2 {{ fill:var(--floor-2); }}
.co {{ font-size:3.4px; fill:var(--text-secondary); text-anchor:middle; }}
.mark {{ stroke:var(--surface-1); stroke-width:0.6; }}
.spotnum {{ font-size:4px; font-weight:700; fill:var(--text-primary); paint-order:stroke; stroke:var(--surface-1); stroke-width:0.8; }}
.filters {{ display:flex; gap:14px; margin:4px 0 8px; }} .filters label {{ display:flex; gap:6px; align-items:center; cursor:pointer; }}
.key {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:middle; }}
table {{ border-collapse:collapse; flex:1; min-width:520px; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--rule); vertical-align:top; }}
th {{ font-size:12px; color:var(--text-secondary); font-weight:600; }}
td.num {{ text-align:right; font-variant-numeric:tabular-nums; }} td.n {{ white-space:nowrap; font-weight:700; }}
tbody tr:hover {{ background:#f6f6f6; }}
tr.group td {{ font-weight:600; padding-top:14px; border-bottom:2px solid var(--rule); }}
.badge {{ display:inline-block; font-size:12px; padding:1px 8px; border-radius:10px; border:1px solid currentColor; }}
.badge.holds {{ color:#006b12; }} .badge.partly {{ color:#8a5a00; }} .badge.rescout, .badge.not_personal {{ color:#555; }}
.hide {{ display:none; }}
</style></head>
<body><div class="viz-root">
<h1>{html.escape(title)}</h1>
<p class="lead">{html.escape(lead)}</p>
{badge_note}
<div class="filters">{legend}</div>
<div class="wrap">
<svg viewBox="{x0} {y0} {w} {h}" role="img" aria-label="Defense utility spots on {map_name.title()}">
<g>{floor}</g><g>{_callouts_svg(map_name)}</g><g>{_spots_svg(map_name, shown_spots)}</g></svg>
<table><thead><tr><th>#</th><th>Utility</th><th>Where (cast from)</th><th>Rounds</th><th>When</th><th>Series</th></tr></thead>
<tbody>{rows}</tbody></table>
</div>
{check_html}
<h2>Evidence</h2><ul>{ev}</ul>
</div>
<script>
document.querySelectorAll('.filters input').forEach(cb => cb.addEventListener('change', () => {{
  document.querySelectorAll('.fam' + cb.dataset.fam).forEach(el => el.classList.toggle('hide', !cb.checked));
}}));
</script></body></html>"""


# --- report builders ----------------------------------------------------------------------

def _resolve(names: dict[str, str], wanted: str) -> str:
    """Name (or id) to id. Two players can share a name: take the one with the most series, and say so."""
    if wanted in names:
        return wanted
    hits = [k for k, v in names.items() if str(v).lower() == wanted.lower()]
    if not hits:
        raise SystemExit(f"Unknown name: {wanted}")
    if len(hits) > 1:
        counts = utility.series_counts()
        hits.sort(key=lambda k: -counts.get(k, 0))
        print(f"note: {len(hits)} entries named {wanted!r}; using id {hits[0]} (most series). Pass an id to choose.")
    return hits[0]


def _span(pr: pd.DataFrame) -> str:
    return f"{pr.date.min()} to {pr.date.max()}" if len(pr) else "no matches"


def _evidence(pr: pd.DataFrame, casts: pd.DataFrame) -> list[str]:
    n_rounds = len(pr[["series_id", "game_id", "round"]].drop_duplicates())
    return [
        f"{pr.series_id.nunique()} series, {n_rounds} defense rounds, {len(casts)} placeable-utility casts, {_span(pr)}.",
        f"A spot groups casts of one ability within {SPOT_RADIUS // 100} m; shown when used in at least {MIN_SHARE:.0%} "
        f"of the rounds in which that agent was played. Rounds = rounds with at least one cast in the spot.",
        "Positions are where the ability was cast from (GRID records the caster, not the landing point); "
        "measured median position error at the moment of an event is under 1 m.",
        "Floor plan drawn from where players stood in these matches; location names from the community callout list.",
    ]


def team_report(team: str, map_name: str, before: str | None = None, after: str | None = None) -> str:
    team_id = _resolve(utility.team_names(), team)
    casts, pr = utility.scope(map_name, team_id=team_id, before=before, after=after)
    spots = utility.spots(casts, pr)
    name = utility.team_names()[team_id]
    return render(f"{name} on {map_name.title()}: defense utility", name, map_name, spots, _evidence(pr, casts))


def _same(a: Spot, b: Spot) -> bool:
    return a.ability == b.ability and math.hypot(a.x - b.x, a.y - b.y) <= 2 * SPOT_RADIUS


def compare(pred: list[Spot], actual: list[Spot]) -> dict:
    """How the report held up. recall: the team's main spots that the report had.
    precision: the report's spots, for the agents the team actually played, that the team used."""
    p, a = shown(pred), shown(actual)
    played = {s.agent for s in actual}
    p_played = [s for s in p if s.agent in played]
    return {
        "recall": (sum(any(_same(x, y) for y in p) for x in a), len(a)),
        "precision": (sum(any(_same(x, y) for y in actual) for x in p_played), len(p_played)),
        "agents": sorted(played),
    }


def roster_report(players: list[str], map_name: str, before: str, check_team: str | None = None) -> str:
    pn = utility.player_names()
    ids = [_resolve(pn, p) for p in players]
    casts, pr = utility.scope(map_name, players=ids, before=before)
    spots = utility.spots(casts, pr)
    badge = evaluate.badges()[SETUP_HABIT]
    teams = utility.team_names()
    came_from = pr.groupby("team_id").series_id.nunique().sort_values(ascending=False)
    evidence = _evidence(pr, casts) + [
        "Built from each player's own history before " + before + ", on these teams: "
        + ", ".join(f"{teams.get(t, t)} ({n} series)" for t, n in came_from.items()) + "."
    ]
    check = None
    if check_team:
        team_id = _resolve(teams, check_team)
        a_casts, a_pr = utility.scope(map_name, team_id=team_id, after=before)
        actual = utility.spots(a_casts, a_pr, min_rounds=2)
        c = compare(spots, actual)
        a_rounds = len(a_pr[["series_id", "game_id", "round"]].drop_duplicates())
        name = teams[team_id]
        check = [
            f"{name} then played {a_pr.series_id.nunique()} series on {map_name.title()} "
            f"({a_rounds} defense rounds, {_span(a_pr)}), with " + ", ".join(x.title() for x in c["agents"]) + ".",
            f"{c['recall'][0]} of their {c['recall'][1]} main set-up spots were in this report "
            f"(same ability, within {2 * SPOT_RADIUS // 100} m).",
            f"For the agents they played, {c['precision'][0]} of the {c['precision'][1]} spots in this report were used again.",
        ]
        if actual:
            check.append("Their most used spot: " + actual[0].sentence() + ".")
    title = f"New roster on {map_name.title()}: defense utility expected from each player's history"
    return render(title, "This roster", map_name, spots, evidence, badge=badge, check=check)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--team")
    ap.add_argument("--players", help="comma-separated player names (roster mode)")
    ap.add_argument("--before", help="only matches before this date (YYYY-MM-DD)")
    ap.add_argument("--after", help="only matches on or after this date (team mode)")
    ap.add_argument("--check-team", help="roster mode: compare with this team's matches after --before")
    a = ap.parse_args()
    if a.players:
        page = roster_report(a.players.split(","), a.map, a.before or date.today().isoformat(), a.check_team)
        stem = f"roster_{a.map}_{a.before}"
    elif a.team:
        page = team_report(a.team, a.map, a.before, a.after)
        stem = f"{a.team.lower().replace(' ', '_')}_{a.map}"
    else:
        raise SystemExit("Give --team or --players")
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{stem}.html"
    out.write_text(page, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
