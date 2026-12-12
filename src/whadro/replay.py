"""Replay harness: execute a plan against 'reality' to compare static and adaptive policies.

The planner only ever sees a forecast. Reality (observed weather, actual travel times, alerts
issued during the day, sudden closures, longer visits) is revealed step by step. A *static*
traveler follows the morning plan and skips stops that turn out to be impossible; an *adaptive*
traveler also reacts to updates through ``check_triggers`` and ``replan``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .evaluation import stability_delta
from .models import BREAK, HOTEL_ID, SafetyAlert
from .problem import Problem
from .replan import (
    ExecState,
    TriggerConfig,
    apply_travel_belief,
    build_state_problem,
    check_triggers,
    replan,
)
from .solver import Plan, Planner, SolverConfig
from .travel import NoisyTravel, TravelModel
from .weather import Forecast, ScoreModel, WeatherScenario


@dataclass
class Truth:
    """What actually happens during the day."""

    observed: WeatherScenario
    travel: TravelModel
    alerts: list[SafetyAlert] = field(default_factory=list)  # revealed at ``issued_min``
    closures: dict[str, int] = field(default_factory=dict)  # poi id -> minute it closes early
    duration_scale: dict[str, float] = field(default_factory=dict)


@dataclass
class DayResult:
    policy: str
    utility: float  # realised sum of base score x observed weather compatibility
    visited: list[str]
    skipped: list[str]
    travel_min: float
    late_min: float
    replans: int
    mean_stability: float  # mean Delta over replans (0 if none)
    objective: float  # utility - beta*travel/Tref - late_weight*late/Tref
    base_objective: float = 0.0  # utility - beta*travel/Tref (before any lateness penalty)
    late_hours: float = 0.0  # late_min / Tref
    reasons: list[str] = field(default_factory=list)

    def objective_with(self, late_weight: float) -> float:
        """Composite realised objective for a given price of lateness (per Tref minutes late)."""
        return self.base_objective - late_weight * self.late_hours


def make_truth(problem: Problem, seed: int, sigma: float = 0.15) -> Truth:
    """Draw a plausible day from the forecast: pick one scenario as the weather that happens,
    add travel noise, a possible congestion window, a possible late alert and closure."""
    rng = random.Random(f"truth|{seed}")
    probs = [s.probability for s in problem.forecast.scenarios]
    observed = rng.choices(problem.forecast.scenarios, weights=probs)[0]
    incidents = []
    if rng.random() < 0.5:
        start = rng.randrange(10 * 60, 16 * 60, 30)
        incidents.append((start, start + rng.choice([60, 90]), rng.uniform(1.5, 2.2)))
    heavy = max(observed.intensity("rain", h) for h in range(24))
    alerts = []
    if heavy >= 0.9 or rng.random() < 0.1:
        a = rng.randrange(14 * 60, 17 * 60, 30)
        alerts.append(
            SafetyAlert(a, a + 150, issued_min=a - rng.choice([30, 60, 90]), label="storm")
        )
    closures = {}
    if problem.pois and rng.random() < 0.2:
        victim = rng.choice(problem.pois)
        closures[victim.id] = rng.randrange(11 * 60, 15 * 60, 30)
    scale = {q.id: rng.uniform(0.9, 1.4) for q in problem.pois if rng.random() < 0.3}
    return Truth(
        observed=observed,
        travel=NoisyTravel(problem.travel, sigma=sigma, seed=seed, incidents=incidents),
        alerts=alerts,
        closures=closures,
        duration_scale=scale,
    )


def run_day(
    problem: Problem,
    truth: Truth,
    policy: str = "adaptive",
    solver: SolverConfig | None = None,
    triggers: TriggerConfig | None = None,
    mu: float = 0.3,
    plan: Plan | None = None,
    late_weight: float = 1.0,
) -> DayResult:
    """Execute the day. ``policy`` is "static" or "adaptive"."""
    if policy not in ("static", "adaptive"):
        raise ValueError("policy must be 'static' or 'adaptive'")
    cfg = problem.config
    solver = solver or SolverConfig(iterations=300)
    triggers = triggers or TriggerConfig()
    # realised utility uses the observed weather and no risk adjustment
    realised = ScoreModel(Forecast([truth.observed]), cfg)

    # alerts known at the start of the day are part of the morning plan
    known0 = [a for a in truth.alerts if a.issued_min <= cfg.day_start_min]
    morning = problem.replace(alerts=list(problem.alerts) + known0)
    plan = plan or Planner(morning, solver).solve()
    route = list(plan.route)
    planned_scores = {s.node: s.score for s in plan.schedule.stops if s.kind == "poi"}

    state = ExecState(HOTEL_ID, float(cfg.day_start_min), [], False, float(cfg.day_start_min))
    utility = travel_total = 0.0
    skipped: list[str] = []
    ratios: list[float] = []
    stabilities: list[float] = []
    reasons: list[str] = []
    replans = 0
    last_leg: tuple[float, float] | None = None

    def go(dest: str) -> float:
        leg = truth.travel.minutes(state.node, dest, state.time)
        return leg

    while route:
        nxt = route[0]
        if nxt == BREAK:
            leg = go(HOTEL_ID)
            travel_total += leg
            planned = problem.travel.minutes(state.node, HOTEL_ID, state.time)
            last_leg = (planned, leg)
            ratios.append(leg / max(planned, 1e-6))
            state.time += leg + cfg.break_min
            state.node, state.break_used, state.rest_end = HOTEL_ID, True, state.time
            route.pop(0)
        else:
            poi = problem.poi(nxt)
            leg = go(nxt)
            arrive = state.time + leg
            start = max(arrive, float(poi.open_min))
            end = start + poi.duration_min * truth.duration_scale.get(nxt, 1.0)
            closed = nxt in truth.closures and truth.closures[nxt] <= end
            blocked = (
                closed
                or end > poi.close_min
                or any(a.blocks(poi, start, end) for a in truth.alerts)
            )
            if blocked:
                skipped.append(nxt)
                route.pop(0)
                continue
            planned = problem.travel.minutes(state.node, nxt, state.time)
            last_leg = (planned, leg)
            ratios.append(leg / max(planned, 1e-6))
            travel_total += leg
            utility += realised.score(poi, start)
            state.visited.append(nxt)
            state.node, state.time = nxt, end
            route.pop(0)

        if policy == "adaptive" and route:
            hour = int(state.time // 60)
            forecast = problem.forecast.condition_on(truth.observed, hour)
            alerts = list(problem.alerts) + [a for a in truth.alerts if a.issued_min <= state.time]
            closed_known = {i for i, t in truth.closures.items() if t <= state.time}
            belief = apply_travel_belief(problem.travel, ratios)
            upd = build_state_problem(
                problem,
                state,
                forecast=forecast,
                alerts=alerts,
                closed=closed_known,
                travel=belief,
                remaining_old=route,
                mu=mu,
            )
            why = check_triggers(upd, route, planned_scores, last_leg, triggers)
            if why:
                new = replan(upd, solver)
                stabilities.append(stability_delta(route, new.route, cfg.kappa))
                reasons.extend(why)
                route = list(new.route)
                planned_scores = {s.node: s.score for s in new.schedule.stops if s.kind == "poi"}
                replans += 1

    leg = go(HOTEL_ID)
    travel_total += leg
    end_time = state.time + leg
    late = max(0.0, end_time - cfg.day_end_min)
    base_obj = utility - cfg.beta * travel_total / cfg.t_ref_min
    obj = base_obj - late_weight * late / cfg.t_ref_min
    return DayResult(
        policy=policy,
        utility=utility,
        visited=list(state.visited),
        skipped=skipped,
        travel_min=travel_total,
        late_min=late,
        replans=replans,
        mean_stability=sum(stabilities) / len(stabilities) if stabilities else 0.0,
        objective=obj,
        base_objective=base_obj,
        late_hours=late / cfg.t_ref_min,
        reasons=reasons,
    )
