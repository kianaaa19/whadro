import pytest

from whadro import BREAK, Config, Planner, SolverConfig, exact_solve, objective, simulate
from whadro.baselines import (
    hotel_distance_sort,
    nearest_neighbor,
    preference_greedy,
    weather_unaware_alns,
)
from whadro.generators import make_instance
from whadro.solver import normalize

from .helpers import line_problem, poi


def solve(p, iters=150, seed=0, **kw):
    return Planner(p, SolverConfig(iterations=iters, seed=seed, **kw)).solve()


def test_empty_instance():
    p = line_problem([poi("a", close_min=541)])  # cannot be visited at all
    plan = solve(p)
    assert plan.route == [] and "a" in plan.excluded


@pytest.mark.parametrize("seed", range(4))
def test_plans_are_feasible_and_deterministic(seed):
    p = make_instance(15, seed=seed)
    a, b = solve(p, seed=3), solve(p, seed=3)
    assert simulate(p, a.route).feasible
    assert a.route == b.route and a.objective == pytest.approx(b.objective)
    assert a.objective == pytest.approx(objective(p, a.route))


def test_alns_not_worse_than_baselines():
    for seed in range(4):
        p = make_instance(20, seed=seed, weather="mixed")
        ours = solve(p, 300).objective
        for fn in (preference_greedy, hotel_distance_sort, nearest_neighbor):
            assert ours >= objective(p, fn(p)) - 1e-9


def test_baselines_are_feasible():
    p = make_instance(25, seed=2, with_alert=True)
    for fn in (preference_greedy, hotel_distance_sort, nearest_neighbor, weather_unaware_alns):
        assert simulate(p, fn(p)).feasible


def test_close_to_exact_on_small_instances():
    """ALNS can never beat the optimum, and on average it should be within 2% of it."""
    gaps = []
    for seed in range(1, 9):
        p = make_instance(6, seed=seed)
        ex = exact_solve(p)
        assert ex.complete
        got = solve(p, 300).objective
        assert got <= ex.objective + 1e-9
        gap = (ex.objective - got) / max(ex.objective, 1e-9)
        assert gap <= 0.10, (seed, gap)  # seed 4 is a known hard instance (6.6% at 300 iterations)
        gaps.append(gap)
    assert sum(gaps) / len(gaps) <= 0.02


def test_exact_is_optimal_on_hand_built_case():
    pois = [
        poi("good", quality=1, user_match=1, category_fit=1),
        poi("bad", quality=0, user_match=0, category_fit=0),
    ]
    p = line_problem(pois, minutes=10, config=Config(beta=0.5))
    ex = exact_solve(p)
    assert ex.route == ["good"]


def test_mandatory_is_included_when_feasible():
    p = make_instance(12, seed=5, n_mandatory=2)
    plan = solve(p, 300)
    for q in p.pois:
        if q.mandatory and q.id not in plan.excluded:
            assert q.id in plan.route


def test_break_is_used_when_fatigue_binds():
    pois = [poi(f"p{i}", duration_min=120, close_min=1300) for i in range(4)]
    cfg = Config(fatigue_limit_min=360, day_end_min=1260, beta=0.1)
    p = line_problem(pois, minutes=5, config=cfg)
    plan = solve(p, 200)
    assert plan.uses_break and len(plan.pois) == 4
    no_break = line_problem(
        pois,
        minutes=5,
        config=Config(fatigue_limit_min=360, day_end_min=1260, beta=0.1, allow_break=False),
    )
    assert len(solve(no_break, 200).pois) < 4


def test_weather_aware_order_puts_indoor_first_during_rain():
    from whadro import Forecast
    from whadro.weather import make_scenario

    fc = Forecast([make_scenario(1.0, rain=(9, 11, 0.95))])  # rain until 11:00
    park = poi("park", outdoor=True, duration_min=60)
    museum = poi("museum", duration_min=120)
    cfg = Config(day_end_min=1140, beta=0.05, rho=0.0)
    p = line_problem([park, museum], minutes=5, config=cfg, forecast=fc)
    plan = solve(p, 200)
    assert plan.route == ["museum", "park"]
    park_stop = next(s for s in plan.schedule.stops if s.node == "park")
    assert park_stop.compat > 0.95  # visited after the rain has stopped


def test_alert_removes_outdoor_poi_from_plan():
    p = make_instance(15, seed=3, with_alert=True)
    plan = solve(p, 200)
    for s in plan.schedule.stops:
        if s.kind == "poi" and p.poi(s.node).outdoor:
            assert s.end <= 15 * 60 or s.start >= 18 * 60


def test_normalize():
    assert normalize([BREAK, "a", BREAK]) == ["a"]
    assert normalize([BREAK, "a"], allow_leading_break=True) == [BREAK, "a"]
    assert normalize(["a", BREAK, "b", BREAK]) == ["a", BREAK, "b"]


def test_operators_always_return_feasible_or_neg_inf():
    p = make_instance(18, seed=4)
    pl = Planner(p, SolverConfig(iterations=1, seed=1))
    route = pl.initial_solution()
    for name, d in pl.destroy_ops.items():
        for q in (1, 2, 3):
            partial = d(route, min(q, len([x for x in route if x != BREAK])))
            for rname, r in pl.repair_ops.items():
                out = pl._norm(r(partial))
                assert simulate(p, out).feasible, (name, rname)
    assert pl.polish(route) is not None
