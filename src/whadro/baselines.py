"""Simple baselines used in the evaluation (paper Section 6)."""

from __future__ import annotations

from .evaluation import simulate
from .models import HOTEL_ID
from .problem import Problem
from .solver import Planner, SolverConfig


def _append_if_feasible(p: Problem, route: list[str], poi_id: str) -> bool:
    if simulate(p, route + [poi_id]).feasible:
        route.append(poi_id)
        return True
    return False


def preference_greedy(p: Problem) -> list[str]:
    """Pick by base preference score (no weather, no joint routing) and append if feasible."""
    route: list[str] = []
    order = sorted(p.pois, key=lambda q: (-p.scores.base(q), q.id))
    for q in order:
        _append_if_feasible(p, route, q.id)
    return route


def hotel_distance_sort(p: Problem) -> list[str]:
    """Visit POIs in ascending distance from the hotel (the naive hotel-anchored rule)."""
    route: list[str] = []
    order = sorted(p.pois, key=lambda q: (p.travel.km(HOTEL_ID, q.id), q.id))
    for q in order:
        _append_if_feasible(p, route, q.id)
    return route


def nearest_neighbor(p: Problem) -> list[str]:
    """Repeatedly go to the nearest (by travel time) feasible unvisited POI."""
    route: list[str] = []
    remaining = {q.id for q in p.pois}
    while remaining:
        sch = simulate(p, route, detail=True)
        if sch.stops:
            last, t = sch.stops[-1].node, sch.stops[-1].end
        else:
            last, t = p.start_node, p.t0
        ranked = sorted(remaining, key=lambda i: (p.travel.minutes(last, i, t), i))
        for cand in ranked:
            if _append_if_feasible(p, route, cand):
                remaining.discard(cand)
                break
            remaining.discard(cand)  # infeasible as a next stop; it will not become feasible later
        else:
            break
    return route


def weather_unaware_alns(p: Problem, iterations: int = 600, seed: int = 0) -> list[str]:
    """ALNS that scores POIs without weather. Official safety alerts are still respected."""
    return (
        Planner(p.without_weather(), SolverConfig(iterations=iterations, seed=seed)).solve().route
    )


def deterministic_weather_alns(p: Problem, iterations: int = 600, seed: int = 0) -> list[str]:
    """ALNS against the mean forecast only, i.e. without handling forecast uncertainty."""
    return (
        Planner(p.deterministic_weather(), SolverConfig(iterations=iterations, seed=seed))
        .solve()
        .route
    )
