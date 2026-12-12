"""Schedule simulation, feasibility checks and the objective function F(pi)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from .models import BREAK, EPS, HOTEL_ID
from .problem import Problem


@dataclass
class Stop:
    node: str
    arrival: float
    start: float
    end: float
    wait: float
    score: float  # risk-adjusted score S~ (0 for a hotel break)
    compat: float  # expected weather compatibility E[W]
    kind: str  # "poi" or "break"


@dataclass
class Schedule:
    feasible: bool
    reason: str = "ok"
    stops: list[Stop] = field(default_factory=list)
    utility: float = 0.0
    travel_min: float = 0.0
    wait_min: float = 0.0
    km: float = 0.0
    end_time: float = 0.0  # arrival back at the hotel


def _bad(reason: str) -> Schedule:
    return Schedule(False, reason)


def simulate(p: Problem, route: Sequence[str], detail: bool = False) -> Schedule:
    """Walk through ``route`` (POI ids and at most one BREAK token) and check all hard constraints.

    The route starts at ``p.start_node`` and ends at the hotel. An empty route is always
    feasible (going straight back to the hotel is never optional).
    """
    cfg = p.config
    t = p.t0
    cur = p.start_node
    limit = cfg.fatigue_limit_min
    rest_end = t - p.initial_active_min
    tt = p.travel.minutes
    kmf = p.travel.km
    scores = p.scores
    stops: list[Stop] = []
    utility = travel = wait_total = km = 0.0
    seen: set[str] = set()
    breaks = 0
    has_poi = False

    for node in route:
        if node == BREAK:
            breaks += 1
            if breaks > 1:
                return _bad("second_break")
            if not (cfg.allow_break and p.break_available):
                return _bad("break_not_allowed")
            leg = tt(cur, HOTEL_ID, t)
            a = t + leg
            if a - rest_end > limit + EPS:
                return _bad("fatigue")
            end = a + cfg.break_min
            if end > cfg.day_end_min + EPS:
                return _bad("day_end")
            travel += leg
            km += kmf(cur, HOTEL_ID)
            if detail:
                stops.append(Stop(HOTEL_ID, a, a, end, 0.0, 0.0, 1.0, "break"))
            cur, t, rest_end = HOTEL_ID, end, end
            continue

        if node in seen:
            return _bad("duplicate")
        seen.add(node)
        poi = p._by_id.get(node)
        if poi is None:
            return _bad("unknown_poi")
        if node in p.closed_ids:
            return _bad("closed")
        leg = tt(cur, node, t)
        a = t + leg
        s = a if a >= poi.open_min else float(poi.open_min)
        w = s - a
        if w > cfg.max_wait_min + EPS:
            return _bad("wait")
        e = s + poi.duration_min
        if e > poi.close_min + EPS:
            return _bad("closed")
        if e > cfg.day_end_min + EPS:
            return _bad("day_end")
        if poi.outdoor:
            for al in p.alerts:
                if s < al.end_min and e > al.start_min:
                    return _bad("alert")
        if e - rest_end > limit + EPS:
            return _bad("fatigue")
        sc = scores.score(poi, s)
        utility += sc
        travel += leg
        wait_total += w
        km += kmf(cur, node)
        if detail:
            stops.append(Stop(node, a, s, e, w, sc, scores.expected_compat(poi, s), "poi"))
        cur, t = node, e
        has_poi = True

    if not route:
        return Schedule(True, "ok", [], 0.0, 0.0, 0.0, 0.0, t)

    leg = tt(cur, HOTEL_ID, t)
    a = t + leg
    if a > cfg.day_end_min + EPS:
        return _bad("day_end")
    if has_poi and a - rest_end > limit + EPS:
        return _bad("fatigue")
    travel += leg
    km += kmf(cur, HOTEL_ID)
    return Schedule(True, "ok", stops, utility, travel, wait_total, km, a)


def stability_delta(old: Sequence[str], new: Sequence[str], kappa: float) -> float:
    """Plan-change measure Delta = (|dropped| + |added| + kappa * inversions) / max(1, |old|)."""
    old_p = [x for x in old if x != BREAK]
    new_p = [x for x in new if x != BREAK]
    old_set, new_set = set(old_p), set(new_p)
    dropped = len(old_set - new_set)
    added = len(new_set - old_set)
    pos_old = {x: i for i, x in enumerate(old_p)}
    kept = [x for x in new_p if x in old_set]
    inv = 0
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if pos_old[kept[i]] > pos_old[kept[j]]:
                inv += 1
    return (dropped + added + kappa * inv) / max(1, len(old_p))


def objective(p: Problem, route: Sequence[str], sched: Schedule | None = None) -> float:
    """F(pi) = sum S~ - beta*T/Tref - rho*wait/Tref - mu*Delta - penalty*missing_mandatory."""
    sched = sched if sched is not None else simulate(p, route)
    if not sched.feasible:
        return -math.inf
    cfg = p.config
    f = sched.utility - cfg.beta * sched.travel_min / cfg.t_ref_min
    f -= cfg.rho * sched.wait_min / cfg.t_ref_min
    if cfg.mu > 0 and p.old_route is not None:
        f -= cfg.mu * stability_delta(p.old_route, route, cfg.kappa)
    if cfg.mandatory_penalty > 0:
        in_route = set(route)
        missing = sum(1 for q in p.pois if q.mandatory and q.id not in in_route)
        f -= cfg.mandatory_penalty * missing
    return f
