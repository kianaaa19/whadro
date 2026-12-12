"""Event-triggered replanning with a plan-stability penalty."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .evaluation import simulate
from .models import BREAK, SafetyAlert
from .problem import Problem
from .solver import Plan, Planner, SolverConfig
from .travel import ScaledTravel, TravelModel
from .weather import Forecast


@dataclass
class TriggerConfig:
    """Thresholds deciding when a change is large enough to justify replanning."""

    theta_t: float = 0.25  # relative travel-time deviation of the last leg
    min_delay_min: float = 5.0  # ... and at least this many absolute minutes
    theta_w: float = 0.20  # relative drop of a remaining POI's risk-adjusted score
    min_score_drop: float = 0.05  # ... and at least this much in absolute score


@dataclass
class ExecState:
    """Where the traveler is and what has happened so far."""

    node: str
    time: float
    visited: list[str] = field(default_factory=list)
    break_used: bool = False
    rest_end: float = 0.0  # when the traveler last finished resting (day start at the beginning)


def build_state_problem(
    base: Problem,
    state: ExecState,
    *,
    forecast: Forecast | None = None,
    alerts: Iterable[SafetyAlert] | None = None,
    closed: Iterable[str] = (),
    travel: TravelModel | None = None,
    remaining_old: Sequence[str] | None = None,
    mu: float | None = None,
) -> Problem:
    """The sub-problem for the rest of the day, starting where the traveler is now."""
    cfg = base.config if mu is None else dataclasses.replace(base.config, mu=mu)
    visited = set(state.visited)
    return Problem(
        hotel=base.hotel,
        pois=[q for q in base.pois if q.id not in visited],
        travel=travel if travel is not None else base.travel,
        forecast=forecast if forecast is not None else base.forecast,
        config=cfg,
        alerts=list(base.alerts if alerts is None else alerts),
        start_node=state.node,
        start_time=state.time,
        initial_active_min=max(0.0, state.time - state.rest_end),
        break_available=cfg.allow_break and not state.break_used,
        old_route=[x for x in remaining_old if x != BREAK] if remaining_old is not None else None,
        closed_ids=frozenset(closed),
    )


def check_triggers(
    updated: Problem,
    remaining_route: Sequence[str],
    planned_scores: dict[str, float],
    leg: tuple[float, float] | None = None,
    cfg: TriggerConfig | None = None,
) -> list[str]:
    """Return human-readable reasons why the remaining plan should be recomputed (empty = keep).

    ``leg`` is (planned_minutes, actual_minutes) of the leg just completed.
    """
    cfg = cfg or TriggerConfig()
    reasons: list[str] = []
    if leg is not None:
        planned, actual = leg
        dev = abs(actual - planned) / max(planned, 1e-6)
        if dev > cfg.theta_t and abs(actual - planned) >= cfg.min_delay_min:
            reasons.append(f"travel time deviated by {dev:.0%} on the last leg")
    if not remaining_route:
        return reasons
    sch = simulate(updated, list(remaining_route), detail=True)
    if not sch.feasible:
        reasons.append(f"remaining plan is no longer feasible ({sch.reason})")
        return reasons
    for s in sch.stops:
        if s.kind != "poi":
            continue
        old = planned_scores.get(s.node)
        if old is None or old <= 1e-9:
            continue
        drop = (old - s.score) / old
        if drop > cfg.theta_w and (old - s.score) >= cfg.min_score_drop:
            reasons.append(
                f"weather outlook for {s.node} worsened (score {old:.2f} -> {s.score:.2f})"
            )
    return reasons


def replan(updated: Problem, solver: SolverConfig | None = None) -> Plan:
    """Optimise the rest of the day, warm-started from the previous remaining route."""
    solver = solver or SolverConfig(iterations=600)
    planner = Planner(updated, solver)
    warm = [x for x in (updated.old_route or []) if x in {q.id for q in updated.pois}]
    plan = planner.solve(initial=warm if warm else None)
    return plan


def apply_travel_belief(base: TravelModel, ratios: Sequence[float]) -> TravelModel:
    """Scale future legs by a damped estimate of recent slowdown.

    Uses the mean observed/planned ratio of the last three legs, shrunk halfway towards 1 because
    congestion is usually temporary, and clipped to [0.7, 2.5].
    """
    if not ratios:
        return base
    recent = ratios[-3:]
    r = 1.0 + 0.5 * (sum(recent) / len(recent) - 1.0)
    r = min(2.5, max(0.7, r))
    return base if abs(r - 1.0) < 0.02 else ScaledTravel(base, r)
