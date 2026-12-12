"""Adaptive Large Neighborhood Search (ALNS) for the hotel-anchored TD-OPTW."""

from __future__ import annotations

import dataclasses
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .evaluation import Schedule, objective, simulate
from .models import BREAK, HOTEL_ID
from .problem import Problem

NEG_INF = -math.inf


@dataclass
class SolverConfig:
    iterations: int = 1500
    seed: int = 0
    candidate_limit: int = 30  # candidates examined per repair step
    destroy_min: float = 0.1  # fraction of route POIs removed, lower bound
    destroy_max: float = 0.4
    t_start: float = 0.15  # simulated-annealing temperature in objective units
    t_end: float = 0.001
    segment: int = 50  # iterations between operator-weight updates
    reaction: float = 0.2
    rewards: tuple[float, float, float] = (33.0, 9.0, 3.0)  # new best / improved / accepted
    break_move_prob: float = 0.15
    time_limit_s: float | None = None  # leave None for reproducible runs
    polish: bool = True
    weather_aware_ops: bool = True


@dataclass
class Plan:
    route: list[str]
    objective: float
    schedule: Schedule
    iterations: int = 0
    runtime_s: float = 0.0
    excluded: dict[str, str] = field(default_factory=dict)
    operator_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    history: list[tuple[int, float]] = field(default_factory=list)

    @property
    def pois(self) -> list[str]:
        return [x for x in self.route if x != BREAK]

    @property
    def uses_break(self) -> bool:
        return BREAK in self.route


def normalize(route: list[str], allow_leading_break: bool = False) -> list[str]:
    """Drop a duplicate break and a useless one.

    A trailing break is always useless. A leading break is useless when the day starts at the
    hotel with a fresh traveler, but it is meaningful when replanning mid-day (rest first).
    """
    out: list[str] = []
    seen_break = False
    for x in route:
        if x == BREAK:
            if seen_break:
                continue
            seen_break = True
        out.append(x)
    while out and out[0] == BREAK and not allow_leading_break:
        out.pop(0)
    while out and out[-1] == BREAK:
        out.pop()
    return out


class Planner:
    """ALNS planner. Reproducible: same problem + same SolverConfig.seed => same plan
    (unless ``time_limit_s`` is set)."""

    def __init__(self, problem: Problem, config: SolverConfig | None = None):
        self.p = problem
        self.cfg = config or SolverConfig()
        self._lead_ok = problem.start_node != HOTEL_ID or problem.initial_active_min > 0
        self.rng = random.Random(self.cfg.seed)
        self._memo: dict[tuple[str, ...], float] = {}
        self.excluded: dict[str, str] = {}
        self.pool: list[str] = []
        # A POI is only dropped if it is impossible on its own. Waiting for an opening time,
        # safety alerts and accumulated fatigue (a hotel break resets it) depend on the rest of
        # the route, so they are not used for filtering.
        relaxed = problem.replace(
            config=dataclasses.replace(problem.config, max_wait_min=24 * 60),
            alerts=[],
            initial_active_min=0.0,
        )
        for q in problem.pois:
            sch = simulate(relaxed, [q.id])
            if sch.feasible:
                self.pool.append(q.id)
            else:
                self.excluded[q.id] = sch.reason
        self._potential = {i: self._static_potential(i) for i in self.pool}
        self._best_score: dict[str, float] = {}
        self.destroy_ops: dict[str, Callable[[list[str], int], list[str]]] = {
            "random_removal": self._d_random,
            "worst_removal": self._d_worst,
            "related_removal": self._d_related,
        }
        self.repair_ops: dict[str, Callable[[list[str]], list[str]]] = {
            "greedy_insertion": lambda r: self._repair_greedy(r),
            "regret2_insertion": self._repair_regret,
            "noisy_greedy_insertion": lambda r: self._repair_greedy(r, noise=0.25),
        }
        if self.cfg.weather_aware_ops:
            self.destroy_ops["weather_risk_removal"] = self._d_weather
            self.repair_ops["weather_aware_insertion"] = lambda r: self._repair_greedy(
                r, weather_aware=True
            )

    # ------------------------------------------------------------------ evaluation helpers
    def _norm(self, route: list[str]) -> list[str]:
        return normalize(route, self._lead_ok)

    def F(self, route: list[str]) -> float:
        key = tuple(route)
        v = self._memo.get(key)
        if v is None:
            if len(self._memo) > 400_000:
                self._memo.clear()
            v = objective(self.p, route)
            self._memo[key] = v
        return v

    def _static_potential(self, poi_id: str) -> float:
        q = self.p.poi(poi_id)
        t = self.p.travel.minutes(HOTEL_ID, poi_id, self.p.t0)
        return self.p.scores.base(q) / (1.0 + t / 30.0)

    def _best_possible_score(self, poi_id: str) -> float:
        v = self._best_score.get(poi_id)
        if v is None:
            q = self.p.poi(poi_id)
            best = 0.0
            s = q.open_min
            last = q.close_min - q.duration_min
            while s <= last:
                best = max(best, self.p.scores.score(q, s))
                s += 30
            v = self._best_score[poi_id] = best
        return v

    def _candidates(self, route: list[str], limit: int | None) -> list[str]:
        used = set(route)
        free = [i for i in self.pool if i not in used]
        if limit is None or len(free) <= limit:
            return free
        free.sort(key=lambda i: -self._potential[i])
        top = free[: limit // 2]
        rest = free[limit // 2 :]
        return top + self.rng.sample(rest, limit - len(top))

    # ------------------------------------------------------------------ construction
    def _options(self, route: list[str], cand: str, base: float) -> list[tuple[float, int]]:
        """All feasible insertion positions of ``cand`` as (objective, position), best first."""
        out = []
        for pos in range(len(route) + 1):
            f = self.F(route[:pos] + [cand] + route[pos:])
            if f > NEG_INF:
                out.append((f, pos))
        out.sort(key=lambda x: -x[0])
        return out

    def _repair_greedy(
        self,
        route: list[str],
        limit: int | None = None,
        weather_aware: bool = False,
        noise: float = 0.0,
    ) -> list[str]:
        """Insert the candidate/position with the largest objective gain until none improves.

        With ``noise`` > 0 the ranking uses gain + U(-noise, noise) (Ropke & Pisinger's noisy
        insertion), which lets the search try insertion orders plain greedy never would.
        """
        route = list(route)
        limit = self.cfg.candidate_limit if limit is None else limit
        while True:
            base = self.F(route)
            best: tuple[float, float, list[str]] | None = None
            for c in self._candidates(route, limit if limit > 0 else None):
                opts = self._options(route, c, base)
                if not opts:
                    continue
                if weather_aware and self.p.poi(c).sensitivity:
                    opts = opts[:3]
                for f, pos in opts:
                    gain = f - base
                    key = gain + (self.rng.uniform(-noise, noise) if noise > 0 else 0.0)
                    if weather_aware and self.p.poi(c).sensitivity:
                        r2 = route[:pos] + [c] + route[pos:]
                        sch = simulate(self.p, r2, detail=True)
                        st = next((s for s in sch.stops if s.node == c), None)
                        if st is not None:
                            key = gain + 0.5 * (st.score - self._best_possible_score(c))
                    if best is None or key > best[0]:
                        best = (key, gain, route[:pos] + [c] + route[pos:])
            if best is None or best[1] <= 1e-9:
                compound = self._compound_break_insert(route, limit)
                if compound is None:
                    return route
                route = compound
                continue
            route = best[2]

    def _compound_break_insert(self, route: list[str], limit: int) -> list[str] | None:
        """Insert one POI *and* the hotel break together.

        A POI that only fits once the traveler has rested can never be added by a single
        insertion, so this joint move is what lets the solver discover the break at all.
        """
        cfg = self.p.config
        if not (cfg.allow_break and self.p.break_available) or BREAK in route:
            return None
        base = self.F(route)
        best: tuple[float, list[str]] | None = None
        for c in self._candidates(route, limit if limit > 0 else None):
            for pos in range(len(route) + 1):
                r1 = route[:pos] + [c] + route[pos:]
                for bp in range(0 if self._lead_ok else 1, len(r1)):
                    r2 = r1[:bp] + [BREAK] + r1[bp:]
                    f = self.F(r2)
                    if f > NEG_INF and (best is None or f > best[0]):
                        best = (f, r2)
        if best is not None and best[0] > base + 1e-9:
            return best[1]
        return None

    def _repair_regret(self, route: list[str]) -> list[str]:
        """Regret-2 insertion: prefer the candidate that loses most if not inserted now."""
        route = list(route)
        while True:
            base = self.F(route)
            best: tuple[float, float, list[str]] | None = None
            for c in self._candidates(route, self.cfg.candidate_limit):
                opts = self._options(route, c, base)
                if not opts or opts[0][0] - base <= 1e-9:
                    continue
                regret = (opts[0][0] - opts[1][0]) if len(opts) > 1 else 1e3
                pos = opts[0][1]
                key = (regret, opts[0][0] - base)
                if best is None or key > (best[0], best[1]):
                    best = (regret, opts[0][0] - base, route[:pos] + [c] + route[pos:])
            if best is None:
                compound = self._compound_break_insert(route, self.cfg.candidate_limit)
                if compound is None:
                    return route
                route = compound
                continue
            route = best[2]

    def initial_solution(self) -> list[str]:
        return self._norm(self._repair_greedy([], limit=0))

    # ------------------------------------------------------------------ destroy operators
    @staticmethod
    def _poi_positions(route: list[str]) -> list[int]:
        return [i for i, x in enumerate(route) if x != BREAK]

    @staticmethod
    def _remove(route: list[str], idx: list[int]) -> list[str]:
        drop = set(idx)
        return [x for i, x in enumerate(route) if i not in drop]

    def _pick_biased(self, ranked: list[int], q: int, power: float = 3.0) -> list[int]:
        """Pick q items from a best-first ranking, biased towards the front (Ropke & Pisinger)."""
        ranked = list(ranked)
        out = []
        while ranked and len(out) < q:
            k = int((self.rng.random() ** power) * len(ranked))
            out.append(ranked.pop(k))
        return out

    def _d_random(self, route: list[str], q: int) -> list[str]:
        pos = self._poi_positions(route)
        return self._remove(route, self.rng.sample(pos, min(q, len(pos))))

    def _d_worst(self, route: list[str], q: int) -> list[str]:
        pos = self._poi_positions(route)
        base = self.F(route)
        contrib = {}
        for i in pos:
            f = self.F(route[:i] + route[i + 1 :])
            contrib[i] = (base - f) if f > NEG_INF else 1e9
        ranked = sorted(pos, key=lambda i: contrib[i])
        return self._remove(route, self._pick_biased(ranked, q))

    def _d_related(self, route: list[str], q: int) -> list[str]:
        pos = self._poi_positions(route)
        sch = simulate(self.p, route, detail=True)
        start = {s.node: s.start for s in sch.stops}
        seed = route[self.rng.choice(pos)]
        maxkm = max(1e-9, max(self.p.travel.km(seed, route[i]) for i in pos))

        def rel(i: int) -> float:
            n = route[i]
            return (
                self.p.travel.km(seed, n) / maxkm + abs(start.get(n, 0) - start.get(seed, 0)) / 600
            )

        ranked = sorted(pos, key=rel)
        return self._remove(route, self._pick_biased(ranked, q, power=2.0))

    def _d_weather(self, route: list[str], q: int) -> list[str]:
        """Remove the POIs whose risk-adjusted weather compatibility is lowest."""
        pos = self._poi_positions(route)
        sch = simulate(self.p, route, detail=True)
        compat = {
            s.node: s.score / max(1e-9, self.p.scores.base(self.p.poi(s.node)))
            for s in sch.stops
            if s.kind == "poi"
        }
        ranked = sorted(pos, key=lambda i: compat.get(route[i], 1.0))
        return self._remove(route, self._pick_biased(ranked, q))

    # ------------------------------------------------------------------ hotel break + polish
    def break_move(self, route: list[str]) -> list[str]:
        """Best placement of the optional hotel break (or none) for a fixed POI order."""
        cfg = self.p.config
        base = [x for x in route if x != BREAK]
        best, best_f = list(route), self.F(route)
        f0 = self.F(base)
        if f0 > best_f:
            best, best_f = base, f0
        if cfg.allow_break and self.p.break_available:
            for pos in range(0 if self._lead_ok else 1, len(base)):
                r = base[:pos] + [BREAK] + base[pos:]
                f = self.F(r)
                if f > best_f + 1e-12:
                    best, best_f = r, f
        return best

    def _neighbors(self, route: list[str]):
        n = len(route)
        for i in range(n):  # relocate
            for j in range(n):
                if i != j:
                    r = route[:i] + route[i + 1 :]
                    r.insert(j, route[i])
                    yield r
        for i in range(n):  # swap
            for j in range(i + 1, n):
                r = list(route)
                r[i], r[j] = r[j], r[i]
                yield r
        for i in range(n):  # 2-opt (segment reversal)
            for j in range(i + 2, n + 1):
                yield route[:i] + route[i:j][::-1] + route[j:]
        for i in self._poi_positions(route):  # drop one
            yield route[:i] + route[i + 1 :]

    def polish(self, route: list[str]) -> list[str]:
        """First-improvement local search with relocate, swap, 2-opt and drop moves."""
        best = self._norm(route)
        best_f = self.F(best)
        for _ in range(20):
            improved = False
            for r in self._neighbors(best):
                r = self._norm(r)
                f = self.F(r)
                if f > best_f + 1e-9:
                    best, best_f, improved = r, f, True
                    break
            if not improved:
                break
        best = self._repair_greedy(best)
        return self._norm(self.break_move(best)) if self.F(best) > NEG_INF else best

    # ------------------------------------------------------------------ main loop
    def solve(self, initial: list[str] | None = None) -> Plan:
        t_begin = time.perf_counter()
        cfg = self.cfg
        cur = self._norm(initial) if initial is not None else self.initial_solution()
        if self.F(cur) == NEG_INF:
            cur = []
        cur = self._norm(self.break_move(cur)) if cur else cur
        f_cur = self.F(cur)
        best, f_best = list(cur), f_cur
        d_names, r_names = list(self.destroy_ops), list(self.repair_ops)
        dw = {k: 1.0 for k in d_names}
        rw = {k: 1.0 for k in r_names}
        dscore = {k: 0.0 for k in d_names}
        rscore = {k: 0.0 for k in r_names}
        calls = {k: 0 for k in d_names + r_names}
        wins = {k: 0 for k in d_names + r_names}
        history = [(0, f_best)]
        done = 0

        for it in range(cfg.iterations):
            if cfg.time_limit_s is not None and time.perf_counter() - t_begin > cfg.time_limit_s:
                break
            done = it + 1
            npois = len(self._poi_positions(cur))
            temp = cfg.t_start * (cfg.t_end / cfg.t_start) ** (it / max(1, cfg.iterations - 1))
            dn = self.rng.choices(d_names, weights=[dw[k] for k in d_names])[0]
            rn = self.rng.choices(r_names, weights=[rw[k] for k in r_names])[0]
            calls[dn] += 1
            calls[rn] += 1
            if npois > 0:
                frac = self.rng.uniform(cfg.destroy_min, cfg.destroy_max)
                q = max(1, int(round(frac * npois)))
                partial = self.destroy_ops[dn](cur, q)
            else:
                partial = list(cur)
            new = self._norm(self.repair_ops[rn](partial))
            if self.rng.random() < cfg.break_move_prob:
                new = self._norm(self.break_move(new))
            f_new = self.F(new)

            reward = 0.0
            if f_new > NEG_INF:
                if f_new > f_best + 1e-9:
                    best, f_best = list(new), f_new
                    cur, f_cur = new, f_new
                    reward = cfg.rewards[0]
                    history.append((it + 1, f_best))
                elif f_new > f_cur + 1e-9:
                    cur, f_cur = new, f_new
                    reward = cfg.rewards[1]
                elif self.rng.random() < math.exp((f_new - f_cur) / max(temp, 1e-12)):
                    cur, f_cur = new, f_new
                    reward = cfg.rewards[2]
            if reward > 0:
                for k in (dn, rn):
                    wins[k] += 1
                dscore[dn] += reward
                rscore[rn] += reward
            if (it + 1) % cfg.segment == 0:
                for names, w, sc in ((d_names, dw, dscore), (r_names, rw, rscore)):
                    for k in names:
                        used = max(1, calls[k])
                        w[k] = (1 - cfg.reaction) * w[k] + cfg.reaction * (sc[k] / used)
                        w[k] = max(w[k], 0.05)
                        sc[k] = 0.0

        if cfg.polish:
            polished = self.polish(best)
            if self.F(polished) > f_best + 1e-9:
                best, f_best = polished, self.F(polished)
        best = self._norm(best)
        sched = simulate(self.p, best, detail=True)
        return Plan(
            route=best,
            objective=objective(self.p, best, sched),
            schedule=sched,
            iterations=done,
            runtime_s=time.perf_counter() - t_begin,
            excluded=dict(self.excluded),
            operator_stats={k: {"calls": calls[k], "improvements": wins[k]} for k in calls},
            history=history,
        )


def plan_route(problem: Problem, **solver_kwargs) -> Plan:
    """Convenience wrapper: ``plan_route(problem, iterations=500, seed=1)``."""
    return Planner(problem, SolverConfig(**solver_kwargs)).solve()
