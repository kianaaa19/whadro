"""Structured, factual explanations of a plan, meant to be narrated by an LLM."""

from __future__ import annotations

import math

from .evaluation import objective
from .problem import Problem
from .solver import Plan


def fmt_time(minutes: float) -> str:
    m = int(round(minutes))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def explain_plan(problem: Problem, plan: Plan) -> dict:
    """Why each stop is in the plan, and why every other POI is not."""
    route = plan.route
    base = objective(problem, route)
    stops = []
    for s in plan.schedule.stops:
        if s.kind == "break":
            stops.append(
                {
                    "node": "HOTEL",
                    "kind": "break",
                    "time": f"{fmt_time(s.start)}-{fmt_time(s.end)}",
                    "reason": "Rest at the hotel; it resets the fatigue clock so later stops fit.",
                }
            )
            continue
        q = problem.poi(s.node)
        without = [x for x in route if x != s.node]
        f2 = objective(problem, without)
        marginal = None if f2 == -math.inf else base - f2
        reasons = [
            f"base preference score {problem.scores.base(q):.2f}",
            f"expected weather compatibility {s.compat:.2f} at {fmt_time(s.start)}",
        ]
        if q.outdoor:
            reasons.append("outdoor POI, scheduled by weather risk")
        if marginal is not None:
            reasons.append(f"adds {marginal:+.2f} to the plan objective")
        else:
            reasons.append("removing it would make the rest of the route infeasible")
        if q.mandatory:
            reasons.append("marked as must-visit")
        stops.append(
            {
                "node": s.node,
                "name": q.name,
                "kind": "poi",
                "time": f"{fmt_time(s.start)}-{fmt_time(s.end)}",
                "reasons": reasons,
            }
        )
    excluded = []
    in_route = set(route)
    for q in problem.pois:
        if q.id in in_route:
            continue
        if q.id in plan.excluded:
            excluded.append(
                {
                    "node": q.id,
                    "name": q.name,
                    "reason": f"impossible today ({plan.excluded[q.id]})",
                }
            )
            continue
        best = -math.inf
        for pos in range(len(route) + 1):
            best = max(best, objective(problem, route[:pos] + [q.id] + route[pos:]))
        if best == -math.inf:
            reason = "no feasible slot in the day (hours, alerts, fatigue or time budget)"
        else:
            reason = f"best possible insertion would change the objective by {best - base:+.2f}"
        excluded.append({"node": q.id, "name": q.name, "reason": reason})
    return {"objective": round(base, 4), "stops": stops, "excluded": excluded}
