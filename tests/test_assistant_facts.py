import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from carryover import scout, utility


def _spot(ability="cyber-cage", players=None, x=1234, y=5678):
    return utility.Spot(
        agent="cypher",
        ability=ability,
        x=x,
        y=y,
        rounds=34,
        of_rounds=38,
        callout="C Site",
        players=players or ["Cypher Player"],
        bands={"Buy phase": 1.0},
        series=4,
        points=np.array([[x, y]]),
        near="C Site, toward C Main",
    )


def _report():
    angle = utility.OpAngle(
        frm="A Sewer", to="A Lobby", kills=3, rounds=2, opening=1, t_med=8,
        players=["Operator Player"], x=100, y=200, vx=900, vy=800,
    )
    op = utility.OpProfile(
        holders=[{"name": "Operator Player", "agents": ["jett"], "op_rounds": 2, "rounds": 4,
                  "kills": 1, "opening": 1, "t_med": 8}],
        spots=[], league_share=0.25, rounds=4, angles=[angle], league_opening=0.5,
    )
    return scout.Report(
        kicker="Opponent scouting",
        title="Cloud9",
        subtitle="Haven, defense side.",
        map_name="haven",
        items=[
            scout.Item(1, _spot(), "own"),
            scout.Item(2, _spot("alarmbot", ["League Private Player"]), "league"),
        ],
        agents=[{"agent": "cypher", "rounds": 38, "series": 4, "players": "Cypher Player"}],
        kpis=[("1", "Their own", "one uncommon set-up")],
        lead="Prepare for Cyber Cage.",
        lead_note="",
        side="defender",
        op=op,
    )


def test_facts_are_plain_text_with_numbered_setups_and_operator_lines():
    result = scout.facts(_report())

    assert set(result) == {"title", "lines"}
    assert result["title"] == "Cloud9"
    assert all(isinstance(line, str) for line in result["lines"])

    setup_lines = [line for line in result["lines"] if re.match(r"\[\d+\]", line)]
    assert len(setup_lines) == 2
    assert setup_lines[0].startswith("[1]")
    assert "34 of 38 defense rounds" in setup_lines[0]
    assert "Counter idea" in setup_lines[0]
    assert "suggestion" in setup_lines[0]
    assert setup_lines[1].startswith("[2]")
    assert "league reference" in setup_lines[1].lower()
    assert "34 of 38 defense rounds" in setup_lines[1]
    assert "Counter idea" not in setup_lines[1]
    assert "League Private Player" not in "\n".join(result["lines"])

    assert any(line.startswith("[Op]") and "Operator Player" in line for line in result["lines"])
    angle_lines = [line for line in result["lines"] if re.match(r"\[O\d+\]", line)]
    assert len(angle_lines) == 1
    assert angle_lines[0].startswith("[O1]")
    assert "A Sewer → A Lobby" in angle_lines[0]
    assert all(not re.search(r"\b(?:x|y|vx|vy)\s*[=:]\s*-?\d", line) for line in result["lines"])


def _check_site_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site_for_assistant_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bundle(tmp_path, facts=None, extra_files=()):
    (tmp_path / "r").mkdir(exist_ok=True)
    (tmp_path / "api").mkdir(exist_ok=True)
    payload = facts if facts is not None else {"title": "Cloud9", "lines": ["[1] 34 of 38 defense rounds."]}
    (tmp_path / "r" / "cloud9-haven.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "api" / "ask.js").write_text("module.exports = async () => {};", encoding="utf-8")
    for name in extra_files:
        (tmp_path / name).write_text("", encoding="utf-8")
    return tmp_path


def test_site_guard_accepts_assistant_facts_and_ask_function(tmp_path):
    root = _bundle(tmp_path)

    assert _check_site_module().problems(root) == []


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"title": "Cloud9", "lines": ["[1] 34 rounds."], "other": "not allowed"}, "assistant file"),
        ({"title": "Cloud9", "lines": ["good", 34]}, "assistant file"),
        ({"title": "Cloud9", "lines": ["The position is x=12."]}, "coordinates"),
    ],
)
def test_site_guard_rejects_invalid_assistant_json(tmp_path, payload, expected):
    root = _bundle(tmp_path, payload)

    assert any(expected in problem for problem in _check_site_module().problems(root))


def test_site_guard_rejects_javascript_other_than_ask_function(tmp_path):
    root = _bundle(tmp_path, extra_files=("api/other.js",))

    problems = _check_site_module().problems(root)

    assert any("api/other.js: file type not allowed" in problem for problem in problems)