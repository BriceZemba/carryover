"""Check the hosted site bundle before it is deployed: aggregates only.

Fails when the bundle in cache/site/ contains
  - a file type other than the page, image and config types the site uses,
  - any data file type (zst, jsonl, parquet, csv, sqlite, duckdb),
  - a report that draws more shapes than its set-ups and aggregate lineups need (a sign that individual casts were drawn),
  - tooltip data with fields other than the aggregate ones the report writes,
  - a report's assistant file (r/<slug>.json) with anything but its title and plain text lines,
  - a report missing tactical sections or percentages without their round denominators,
  - code other than the assistant's one serverless function.

Usage:  python tools/check_site.py [site folder]
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carryover import config  # noqa: E402

ALLOWED = {".html", ".png", ".txt", ".json"}
FUNCTIONS = {"api/ask.js"}  # the only code allowed besides the pages; it holds no data, keys come from the host
FACT_KEYS = {"title", "lines"}
TOOLTIP_KEYS = {"t", "l", "s", "w", "p"}
MAX_SHAPES_PER_SPOT = 4   # halo, disc or ring, anchor; leader lines are <line>
MAX_BYTES = 240_000       # a report holds a few dozen set-ups, never event lists; the largest (G2 Gozen, Haven, 25 set-ups) is 219 KB
INDEX_MAX_BYTES = 400_000  # the coach page carries the menu of every report: names, slugs and counts


def problems(root: Path) -> list[str]:
    out = []
    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        return [f"{root}: empty or missing"]
    for p in files:
        rel = p.relative_to(root).as_posix()
        if p.suffix.lower() not in ALLOWED and rel not in FUNCTIONS:
            out.append(f"{rel}: file type not allowed in the site")
        limit = INDEX_MAX_BYTES if rel == "index.html" else MAX_BYTES
        if p.stat().st_size > limit and p.suffix != ".png":
            out.append(f"{rel}: {p.stat().st_size} bytes, larger than any report should be")
        if not rel.startswith("r/"):
            continue
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            d = json.loads(text)
            if not isinstance(d, dict) or set(d) != FACT_KEYS or not isinstance(d["lines"], list) \
                    or not all(isinstance(x, str) for x in d["lines"]):
                out.append(f"{rel}: assistant file must hold only a title and text lines")
            elif any(re.search(r"\b(x|y|vx|vy)\s*[=:]\s*-?\d", x) for x in d["lines"]):
                out.append(f"{rel}: assistant file holds coordinates")
            else:
                page = p.with_suffix(".html")
                if page.exists():
                    page_text = page.read_text(encoding="utf-8")
                    for line in d["lines"]:
                        for tag in re.findall(r"\[([A-Za-z]*\d+|Op)\]", line):
                            if f'data-tag="{tag}"' not in page_text:
                                out.append(f"{rel}: facts tag [{tag}] has no matching report row")
            continue
        if re.search(r"\bat\s+0%\s+or\s+more\b", text, re.I):
            out.append(f"{rel}: Operator threshold says 'at 0% or more'")
        retakes = re.search(r'<section class="retakes">(.*?)</section>', text, re.S)
        if retakes is not None:
            for row in re.findall(r'<div class="retake-row"[^>]*>.*?</div>', retakes.group(1), re.S):
                if re.search(r"nobody alive in", row, re.I):
                    out.append(f"{rel}: retake row says 'nobody alive in'")
        report_kind = re.search(r'<main data-kind="(team|self|roster)" data-side="(defender|attacker)">', text)
        if report_kind is None:
            out.append(f"{rel}: report kind and side are missing")
        else:
            kind, side = report_kind.groups()
            game_plan = re.search(r'<section class="gameplan" id="gameplan">(.*?)</section>', text, re.S)
            fewest = 1 if kind == "roster" else 3  # a roster has no matches together: fewer sections to draw on
            if game_plan is None:
                if kind != "roster":
                    out.append(f"{rel}: Game plan block is missing")
            else:
                plan_rows = re.findall(r'<li data-tag="(G\d+)">(.*?)</li>', game_plan.group(1), re.S)
                tags = [tag for tag, _ in plan_rows]
                if not fewest <= len(plan_rows) <= 6:
                    out.append(f"{rel}: Game plan must have {fewest} to 6 lines (found {len(plan_rows)})")
                if tags != [f"G{i}" for i in range(1, len(tags) + 1)]:
                    out.append(f"{rel}: Game plan tags are not numbered consecutively from G1")
                for tag, row in plan_rows:
                    links = re.findall(r'<a href="#([^"]+)">see [^<]+</a>', row)
                    if not 1 <= len(links) <= 2 or any(f'id="{link}"' not in text for link in links):
                        out.append(f"{rel}: Game plan [{tag}] has no working section anchor")
                    visible = html.unescape(re.sub(r"<[^>]+>", " ", row))
                    if "%" in visible and not re.search(r"\d+ of \d+|\d+/\d+", visible):
                        out.append(f"{rel}: Game plan [{tag}] percentage lacks counts")
            finding = re.search(r'<div class="finding">(.*?)</div>', text, re.S)
            if finding is not None and re.search(r'<p class="note">', finding.group(1)):
                out.append(f"{rel}: headline note is still in the finding block")
            setup_note = re.search(r'<p class="plain setup-note">(.*?)</p>', text, re.S)
            if finding is not None:
                lead = re.search(r'<p class="lead">(.*?)</p>', finding.group(1), re.S)
                facts_path = p.with_suffix(".json")
                if facts_path.exists():
                    try:
                        facts_data = json.loads(facts_path.read_text(encoding="utf-8"))
                        fact = next((line for line in facts_data.get("lines", []) if line.startswith("Headline: ")), "")
                        note_text = fact[len("Headline: "):]
                        if lead is not None:
                            lead_text = html.unescape(re.sub(r"<[^>]+>", " ", lead.group(1))).strip()
                            if note_text.startswith(lead_text):
                                note_text = note_text[len(lead_text):].strip()
                        if note_text and (setup_note is None or html.unescape(setup_note.group(1)) != note_text):
                            out.append(f"{rel}: headline note is not word-for-word in the set-up intro")
                    except (OSError, ValueError, TypeError):
                        pass
            formation_section = re.search(r'<section class="formations">(.*?)</section>', text, re.S)
            if formation_section is None and side == "defender":
                out.append(f"{rel}: formation section is missing")
            elif formation_section is not None and side == "attacker":
                out.append(f"{rel}: unexpected formation section on an attack report")
            elif formation_section is not None:
                body = formation_section.group(1)
                n_rows = len(re.findall(r'<div class="formation-row"', body))
                measured = len(re.findall(r'\d+ of \d+ rounds \(\d+%\)', body))
                wins = len(re.findall(r'won \d+ of \d+', body))
                if measured < n_rows or wins < n_rows:
                    out.append(f"{rel}: formation percentages or wins lack round counts ({n_rows} rows, {measured} shares, {wins} wins)")
                if "Where the five stand at 0:10" not in body:
                    out.append(f"{rel}: formation section does not name the 0:10 sample")
                if kind != "roster" and ("between 0:10 and 0:30" not in body or 'data-tag="F6"' not in body):
                    out.append(f"{rel}: defense rotation line or citation tag is missing")
                if kind == "roster" and "Formations need matches together" not in body:
                    out.append(f"{rel}: roster formation coverage note is missing")
            site_section = re.search(r'<section class="sitehits">(.*?)</section>', text, re.S)
            expected_site_hits = kind != "roster" and side == "attacker"
            if expected_site_hits and site_section is None:
                out.append(f"{rel}: attack site-hit section is missing")
            elif not expected_site_hits and site_section is not None:
                out.append(f"{rel}: unexpected attack site-hit section")
            elif site_section is not None:
                body = site_section.group(1)
                rows = re.findall(r'(<div class="sitehit-row"[^>]*>.*?</div>)', body, re.S)
                for row in rows:
                    text_row = re.sub(r"<[^>]+>", " ", row)
                    if not re.search(r"\d+ of \d+ attack rounds", text_row):
                        out.append(f"{rel}: site-hit percentage lacks attack-round counts")
                    if not re.search(r"won \d+ of \d+.*?\(\d+%\)", text_row, re.I):
                        out.append(f"{rel}: site-hit win rate lacks round counts")
                    if 'data-sitebuy="' not in row:
                        out.append(f"{rel}: site-hit row is missing Buy-filter counts")
                if "Counts all buy types" in body:
                    out.append(f"{rel}: site-hit section still claims all buy types are counted")
            expected_executes = kind != "roster" and side == "attacker"
            execute_section = re.search(r'<section class="executes">(.*?)</section>', text, re.S)
            if expected_executes and execute_section is None:
                out.append(f"{rel}: attack execute section is missing")
            elif not expected_executes and execute_section is not None:
                out.append(f"{rel}: unexpected attack execute section")
            if re.search(r"it came first in", text, re.I):
                out.append(f"{rel}: old execute call 'it came first in' is still on the page")
            call_section = re.search(r'<section class="sitecalls">(.*?)</section>', text, re.S)
            expected_calls = kind != "roster" and side == "attacker"
            if expected_calls and call_section is None:
                out.append(f"{rel}: attack site-call section is missing")
            elif not expected_calls and call_section is not None:
                out.append(f"{rel}: unexpected site-call section")
            elif call_section is not None:
                for chunk in call_section.group(1).split('<div class="call-row" data-tag="')[1:]:
                    tag = chunk.split('"', 1)[0]
                    row = re.split(r'<div class="call-row|<p class=|<h3', chunk, maxsplit=1)[0]
                    visible = html.unescape(re.sub(r"<[^>]+>", " ", row))
                    if not re.search(r"plant in \d+ of \d+ rounds \(\d+%\)", visible):
                        out.append(f"{rel}: site call [{tag}] lacks its round counts")
                    if not re.search(r"league (?:\d+% \(\d+ of \d+\)|: no rounds to compare \(0 of 0\))", visible):
                        out.append(f"{rel}: site call [{tag}] lacks the league share with counts")
                    if not re.search(r"all their rounds \d+% \(\d+ of \d+\)", visible):
                        out.append(f"{rel}: site call [{tag}] lacks the team's base share with counts")
                    if not re.search(r"Expect about \d+%", visible):
                        out.append(f"{rel}: site call [{tag}] lacks the expected share")
            expected_retakes = side == "defender"
            retake_section = re.search(r'<section class="retakes">(.*?)</section>', text, re.S)
            if expected_retakes and retake_section is None:
                out.append(f"{rel}: defense retake section is missing")
            elif not expected_retakes and retake_section is not None:
                out.append(f"{rel}: unexpected defense retake section")
            ultimate_section = re.search(r'<section class="ultimates">(.*?)</section>', text, re.S)
            if ultimate_section is None:
                out.append(f"{rel}: ultimate section is missing")
            expected_position_map = side == "defender" or (side == "attacker" and kind != "roster")
            position_map = re.search(r'<section class="plant-position-map">(.*?)</section>', text, re.S)
            if expected_position_map and position_map is None:
                out.append(f"{rel}: plant-position map is missing")
            elif not expected_position_map and position_map is not None:
                out.append(f"{rel}: unexpected plant-position map")
            if position_map is not None:
                map_body = position_map.group(1)
                map_markers = re.findall(
                    r'<g class="ppm ([^"]+)" data-callout="([^"]+)" data-rounds="(\d+)">(.*?)</g>',
                    map_body, re.S)
                callouts = [row[1] for row in map_markers]
                if len(callouts) != len(set(callouts)):
                    out.append(f"{rel}: plant-position map repeats a callout marker")
                if re.search(r'data-(?:player|series|game|round|x|y)=|\b(?:player_id|series_id|plant_positions)\b', map_body):
                    out.append(f"{rel}: plant-position map contains raw position records")
                for _classes, name, count, marker in map_markers:
                    if int(count) < 2:
                        out.append(f"{rel}: plant-position callout {name!r} is below the repeated-round threshold")
                    if marker.count("<circle") != 1:
                        out.append(f"{rel}: plant-position callout {name!r} must have exactly one marker")
                if "Text alternative" not in map_body and 'class="ppalt"' not in map_body:
                    out.append(f"{rel}: plant-position map has no text alternative")
            if side == "attacker" and kind != "roster":
                sitehit_rows = re.findall(r'<div class="sitehit-row"[^>]*>.*?</div>', text, re.S)
                for row in sitehit_rows:
                    tag = re.search(r'data-tag="H(\d+)"', row)
                    plant_count = re.search(r'class="site-count">(\d+) of \d+ attack rounds with a plant here', row)
                    if tag and plant_count and int(plant_count.group(1)) >= 5:
                        line_tag = f'A{tag.group(1)}'
                        if f'data-tag="{line_tag}"' not in row or f'[{line_tag}]' not in row:
                            out.append(f"{rel}: site-hit row H{tag.group(1)} is missing its after-plant line")
            if side == "defender":
                if retake_section is not None:
                    for row in re.findall(r'<div class="retake-row"[^>]*>.*?</div>', retake_section.group(1), re.S):
                        if "Retake set-up" not in row:
                            out.append(f"{rel}: retake row is missing its position summary")
            for label, section in (("execute", execute_section), ("retake", retake_section),
                                   ("ultimate", ultimate_section)):
                if section is None:
                    continue
                visible = html.unescape(re.sub(r"<[^>]+>", " ", section.group(1)))
                for sentence in re.split(r";|(?<!\d)\.(?!\d)", visible):
                    if "%" in sentence and not re.search(r"\d+ of \d+", sentence):
                        out.append(f"{rel}: {label} percentage lacks round counts: {sentence.strip()}")
                if re.search(r"(?:caused|because of|leads to).{0,80}won \d+ of \d+|won \d+ of \d+.{0,80}(?:caused|because of|leads to)",
                             visible, re.I | re.S):
                    out.append(f"{rel}: {label} win figure is framed as causal")
            expected_review = kind != "roster"
            for class_name, label in (("firstduels", "First duels"), ("pistols", "pistol sequence")):
                found = re.search(fr'<section class="{class_name}">(.*?)</section>', text, re.S)
                if expected_review and found is None:
                    out.append(f"{rel}: {label} section is missing")
                elif not expected_review and found is not None:
                    out.append(f"{rel}: unexpected {label} section")
                elif found is not None:
                    body = found.group(1)
                    visible = re.sub(r"<[^>]+>", " ", body)
                    if re.search(r"\d+%", visible) and not re.search(r"\d+ of \d+", visible):
                        out.append(f"{rel}: {label} percentages lack round counts")
        buy_summary = re.search(r'<p class="buy-note">(.*?)</p>', text)
        if buy_summary is not None:
            body = buy_summary.group(1)
            if len(re.findall(r'\d+/\d+ \(\d+%\)', body)) != len(re.findall(r'\d+%', body)):
                out.append(f"{rel}: buy percentages lack team-round counts")
        for outcome in re.findall(r'<div class="outcome">(.*?)</div>', text):
            if not any(text in outcome for text in ("too few rounds", "used in every round: nothing to compare")) and not re.fullmatch(
                    r"won \d+ of \d+ with it \(\d+%\) · \d+ of \d+ without \(\d+%\)", outcome):
                out.append(f"{rel}: outcome percentages lack round counts")
        colored_rows = len(re.findall(r'<div class="row fam\d+ layer-(?:own|standard)"', text))
        if text.count('class="reason"') < colored_rows:
            out.append(f"{rel}: a set-up row is missing its Standard/Their own reason")
        counters = re.findall(r'<div class="counter">(.*?)</div>', text, re.S)
        if any(re.search(r"\bwon\b", counter, re.I) for counter in counters):
            out.append(f"{rel}: a counter idea contains a round-win statement")
        if report_kind is not None:
            kind = report_kind.group(1)
            if not re.search(r'<div class="figs">.*?rounds won', text, re.S | re.I):
                out.append(f"{rel}: rounds-won KPI is missing")
            if kind == "roster" and 'class="coverage"' not in text:
                out.append(f"{rel}: roster history coverage line is missing")
        spots = len(re.findall(r'<g class="spot ', text))
        lineup_starts = len(re.findall(r'<g class="lineup ', text))
        lineup_groups = re.findall(r'<g class="lineup [^"]+" data-ln="\d+">(.*?)</g>', text, re.S)
        if len(lineup_groups) != lineup_starts:
            out.append(f"{rel}: malformed lineup marker group")
        for i, group in enumerate(lineup_groups, 1):
            centres = len(re.findall(r"<circle ", group))
            directions = len(re.findall(r"<line ", group))
            if centres != 1 or directions != 1:
                out.append(f"{rel}: lineup {i} has {centres} centres and {directions} directions")
        circles = len(re.findall(r"<circle ", text))
        position_markers = len(re.findall(r'<g class="ppm [^"]+" data-callout="[^"]+" data-rounds="\d+">', text))
        if circles > spots * MAX_SHAPES_PER_SPOT + lineup_starts + position_markers:
            out.append(f"{rel}: {circles} circles for {spots} set-ups and {lineup_starts} lineups")
        m = re.search(r'<script type="application/json" id="tipdata">(.*?)</script>', text, re.S)
        if m:
            for k, v in json.loads(m.group(1)).items():
                if set(v) - TOOLTIP_KEYS:
                    out.append(f"{rel}: tooltip {k} has fields {sorted(set(v) - TOOLTIP_KEYS)}")
    return out


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else config.CACHE_DIR / "site"
    found = problems(root)
    for f in found:
        print("FAIL", f)
    n = sum(1 for _ in root.glob("r/*.html"))
    print(f"{'FAILED' if found else 'OK'}: {n} reports checked in {root}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
