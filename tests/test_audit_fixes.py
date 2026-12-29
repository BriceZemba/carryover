"""Wording and consistency fixes from the page-by-page site audit of 28 December 2026."""

import pandas as pd

from carryover import scout, site, utility


def test_previous_teams_figure_says_how_many_are_left_out():
    assert scout._teams_figure(["A", "B"]) == "A, B"
    assert scout._teams_figure(["A", "B", "C", "D"]) == "A, B and 2 more, listed at the end"


def test_series_between_two_previous_teams_are_explained():
    shared = scout._teams_evidence([("A", 9), ("B", 5), ("C", 4), ("D", 1)], 18, "2026-02-21")
    assert "add up to 19, not 18" in shared
    assert "add up" not in scout._teams_evidence([("A", 9), ("B", 5)], 14, "2026-02-21")


def test_coverage_does_not_deny_history_on_other_agents():
    pr = pd.DataFrame([{"player_id": "p1", "agent": "killjoy"}, {"player_id": "p2", "agent": "viper"}])
    names = {"p1": "Jazzyk1ns", "p2": "melya"}
    chosen = scout._roster_coverage(["p1", "p2"], names, pr, "haven", "defender", ["killjoy", "sova"])
    assert "None with those agents for melya" in chosen
    assert "None" not in scout._roster_coverage(["p1", "p2"], names, pr, "haven", "defender", None)


def test_rotation_moves_explain_more_moves_than_rounds():
    moves = [{"from": "A", "to": "B", "count": 26}, {"from": "B", "to": "A", "count": 9}]
    assert "several players can move in one round" in scout._rotation_moves(moves, 28)
    assert "several players" not in scout._rotation_moves(moves, 40)


def test_self_scouting_note_speaks_as_us():
    note = scout._own_voice("With Vyse's Shear they won 4 of 6 rounds. 3 of their 7 set-ups are their own. Their most used")
    assert note == "With Vyse's Shear we won 4 of 6 rounds. 3 of our 7 set-ups are our own. Our most used"


def test_thin_badge_is_separated_from_the_text_before_it():
    assert scout._thin_badge(2, "rounds").startswith(" <span")
    assert scout._thin_badge(utility.OP_ANGLE_KILLS + 5, "rounds") == ""


def test_coach_page_hides_the_old_report_while_the_next_one_loads():
    assert 'frameLoading(true); f.src = "r/" + s + ".html"' in site.INDEX
    assert ".framebox.loading iframe { visibility:hidden; }" in site.INDEX
    assert "when does he get his kills" not in site.INDEX
