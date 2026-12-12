import pytest

from whadro import BREAK, Config, Planner, SafetyAlert, SolverConfig, simulate
from whadro.generators import make_instance
from whadro.replan import (
    ExecState,
    apply_travel_belief,
    build_state_problem,
    check_triggers,
    replan,
)
from whadro.replay import make_truth, run_day
from whadro.travel import ScaledTravel

S = SolverConfig(iterations=150)


def _midday_state(p, plan):
    first = [x for x in plan.route if x != BREAK][:2]
    st = ExecState(first[-1], 700.0, first, False, float(p.config.day_start_min))
    remaining = [x for x in plan.route if x not in first]
    return st, remaining


def test_replan_excludes_visited_and_starts_from_position():
    p = make_instance(15, seed=1)
    plan = Planner(p, S).solve()
    st, remaining = _midday_state(p, plan)
    upd = build_state_problem(p, st, remaining_old=remaining, mu=0.3)
    new = replan(upd, S)
    assert not set(new.route) & set(st.visited)
    assert upd.start_node == st.node and upd.t0 == 700.0
    assert simulate(upd, new.route).feasible


def test_stability_penalty_reduces_changes():
    from whadro import stability_delta

    deltas = {}
    for mu in (0.0, 3.0):
        total = 0.0
        for seed in range(4):
            p = make_instance(18, seed=seed, weather="mixed")
            plan = Planner(p, S).solve()
            st, remaining = _midday_state(p, plan)
            # a slowdown forces some change
            upd = build_state_problem(
                p, st, remaining_old=remaining, mu=mu, travel=ScaledTravel(p.travel, 1.35)
            )
            total += stability_delta(remaining, replan(upd, S).route, p.config.kappa)
        deltas[mu] = total
    assert deltas[3.0] <= deltas[0.0] + 1e-9


def test_triggers_fire_on_alert_delay_and_stay_quiet_otherwise():
    p = make_instance(15, seed=2)
    plan = Planner(p, S).solve()
    st, remaining = _midday_state(p, plan)
    scores = {s.node: s.score for s in plan.schedule.stops if s.kind == "poi"}
    calm = build_state_problem(p, st, remaining_old=remaining)
    assert check_triggers(calm, remaining, scores, (10.0, 10.5)) == []
    assert check_triggers(calm, remaining, scores, (10.0, 20.0))  # +100% and +10 min
    outdoor = [x for x in remaining if x != BREAK and p.poi(x).outdoor]
    if outdoor:
        alert = build_state_problem(
            p, st, remaining_old=remaining, alerts=[SafetyAlert(st.time.__int__(), 1300)]
        )
        assert any("feasible" in r for r in check_triggers(alert, remaining, scores))


def test_travel_belief_is_damped_and_clipped():
    p = make_instance(5, seed=1)
    assert apply_travel_belief(p.travel, []) is p.travel
    scaled = apply_travel_belief(p.travel, [2.0, 2.0, 2.0])
    assert scaled.scale == pytest.approx(1.5)
    assert apply_travel_belief(p.travel, [10.0] * 3).scale == pytest.approx(2.5)


def test_run_day_is_deterministic_and_well_formed():
    p = make_instance(14, seed=6, weather="mixed")
    truth = make_truth(p, 6)
    plan = Planner(p, S).solve()
    for policy in ("static", "adaptive"):
        a = run_day(p, truth, policy, solver=S, plan=plan)
        b = run_day(p, truth, policy, solver=S, plan=plan)
        assert a.visited == b.visited and a.objective == pytest.approx(b.objective)
        assert not set(a.visited) & set(a.skipped)
        assert len(set(a.visited)) == len(a.visited)
        assert a.objective_with(4.0) <= a.objective_with(1.0) + 1e-12
    assert run_day(p, truth, "static", solver=S, plan=plan).replans == 0
    with pytest.raises(ValueError):
        run_day(p, truth, "psychic", solver=S, plan=plan)


def test_adaptive_never_visits_a_stop_twice_and_reacts_to_alert():
    cfg = Config()
    p = make_instance(16, seed=3, weather="heavy_rain", config=cfg)
    truth = make_truth(p, 3)
    truth.alerts = [SafetyAlert(13 * 60, 19 * 60, issued_min=11 * 60, label="storm")]
    res = run_day(p, truth, "adaptive", solver=S)
    assert len(set(res.visited)) == len(res.visited)
    stat = run_day(p, truth, "static", solver=S)
    assert len(res.skipped) <= len(stat.skipped)
