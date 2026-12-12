"""Exact solver for small instances (depth-first enumeration with feasibility pruning).

Used to measure the optimality gap of the ALNS heuristic. Pruning is valid because the travel
model is FIFO and every hard constraint can only get worse when a route is extended: if a prefix
(plus the return to the hotel) is infeasible, so is every extension of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .evaluation import objective, simulate
from .models import BREAK, HOTEL_ID
from .problem import Problem


@dataclass
class ExactResult:
    route: list[str]
    objective: float
    nodes: int
    complete: bool  # False if the node limit stopped the search early


def exact_solve(problem: Problem, node_limit: int = 3_000_000) -> ExactResult:
    p = problem
    pool = [q.id for q in p.pois]
    best_route: list[str] = []
    best_f = objective(p, [])
    nodes = 0
    complete = True
    can_break = p.config.allow_break and p.break_available
    lead_ok = p.start_node != HOTEL_ID or p.initial_active_min > 0

    def dfs(route: list[str], used: set[str], has_break: bool) -> None:
        nonlocal best_route, best_f, nodes, complete
        if nodes >= node_limit:
            complete = False
            return
        for pid in pool:
            if pid in used:
                continue
            r2 = route + [pid]
            nodes += 1
            sch = simulate(p, r2)
            if not sch.feasible:
                continue
            f = objective(p, r2, sch)
            if f > best_f + 1e-12:
                best_f, best_route = f, r2
            dfs(r2, used | {pid}, has_break)
        if can_break and not has_break and (route or lead_ok):
            r2 = route + [BREAK]
            nodes += 1
            if simulate(p, r2).feasible:
                dfs(r2, used, True)  # a trailing break is dominated, so it is never scored itself

    dfs([], set(), False)
    return ExactResult(best_route, best_f if best_f > -math.inf else -math.inf, nodes, complete)
