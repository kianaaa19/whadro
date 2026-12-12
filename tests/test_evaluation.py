import dataclasses

import pytest

from whadro import BREAK, Config, SafetyAlert, objective, simulate, stability_delta

from .helpers import line_problem, poi


def test_basic_schedule_times():
    p = line_problem([poi("a"), poi("b", duration_min=30)], minutes=10)
    s = simulate(p, ["a", "b"], detail=True)
    assert s.feasible
    a, b = s.stops
    assert (a.arrival, a.start, a.end) == (550, 550, 610)
    assert (b.arrival, b.end) == (620, 650)
    assert s.travel_min == 30  # hotel->a, a->b, b->hotel
    assert s.end_time == 660


def test_empty_route_is_always_feasible():
    p = line_problem([poi("a")], config=Config(day_start_min=600, day_end_min=601))
    assert simulate(p, []).feasible


def test_waiting_for_opening_and_max_wait():
    p = line_problem([poi("late", open_min=600)], minutes=10)
    assert not simulate(p, ["late"]).feasible  # would wait 50 min > 45
    p2 = line_problem([poi("late", open_min=585)], minutes=10)
    s = simulate(p2, ["late"], detail=True)
    assert s.feasible and s.wait_min == pytest.approx(35)


def test_closing_time_and_day_end():
    p = line_problem([poi("a", close_min=600)], minutes=10)
    s = simulate(p, ["a"])
    assert not s.feasible and s.reason == "closed"
    p2 = line_problem([poi("a", close_min=1300)], config=Config(day_end_min=560))
    assert simulate(p2, ["a"]).reason == "day_end"


def test_safety_alert_blocks_outdoor_only():
    alert = [SafetyAlert(540, 700)]
    p = line_problem([poi("out", outdoor=True), poi("in")], alerts=alert)
    assert simulate(p, ["out"]).reason == "alert"
    assert simulate(p, ["in"]).feasible


def test_duplicates_unknown_and_closed_ids():
    p = line_problem([poi("a")], closed_ids=frozenset({"a"}))
    assert simulate(p, ["a"]).reason == "closed"
    p2 = line_problem([poi("a")])
    assert simulate(p2, ["a", "a"]).reason == "duplicate"
    assert simulate(p2, ["zzz"]).reason == "unknown_poi"


def test_fatigue_forces_break():
    pois = [poi(f"p{i}", duration_min=120, close_min=1300) for i in range(4)]
    cfg = Config(fatigue_limit_min=360, day_end_min=1260)
    p = line_problem(pois, minutes=5, config=cfg)
    assert simulate(p, ["p0", "p1", "p2"]).reason == "fatigue"
    assert simulate(p, ["p0", "p1", BREAK, "p2", "p3"]).feasible


def test_break_rules():
    p = line_problem([poi("a"), poi("b")], config=Config(allow_break=False))
    assert simulate(p, ["a", BREAK, "b"]).reason == "break_not_allowed"
    p2 = line_problem([poi("a"), poi("b")])
    assert simulate(p2, ["a", BREAK, BREAK, "b"]).reason == "second_break"
    s = simulate(p2, ["a", BREAK, "b"], detail=True)
    assert s.feasible and [x.kind for x in s.stops] == ["poi", "break", "poi"]


def test_objective_components():
    p = line_problem([poi("a")], minutes=30, config=Config(beta=0.5, rho=0.0))
    s = simulate(p, ["a"])
    expected = s.utility - 0.5 * 60 / 60.0
    assert objective(p, ["a"]) == pytest.approx(expected)
    assert objective(p, ["a", "a"]) == float("-inf")


def test_mandatory_penalty():
    p = line_problem([poi("a", mandatory=True), poi("b")])
    assert objective(p, ["b"]) < objective(p, ["a"]) - 1.0


def test_stability_delta():
    assert stability_delta(["a", "b", "c"], ["a", "b", "c"], 0.5) == 0
    assert stability_delta(["a", "b"], ["a"], 0.5) == pytest.approx(0.5)  # one dropped / 2
    assert stability_delta(["a", "b"], ["a", "b", "c"], 0.5) == pytest.approx(0.5)  # one added
    assert stability_delta(["a", "b"], ["b", "a"], 0.5) == pytest.approx(0.25)  # one inversion
    assert stability_delta([], ["a"], 0.5) == 1.0
    assert stability_delta([BREAK, "a"], ["a"], 0.5) == 0


def test_stability_penalty_in_objective():
    cfg = Config(mu=1.0)
    p = line_problem([poi("a"), poi("b")], config=cfg, old_route=["a", "b"])
    same = objective(p, ["a", "b"])
    swapped = objective(p, ["b", "a"])
    assert swapped < same
    assert dataclasses.replace(cfg, mu=0.0) is not cfg
