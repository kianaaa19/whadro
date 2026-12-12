"""Reproducible benchmark: baselines vs WHADRO, optimality gap, and static vs adaptive replay.

Everything is seeded and uses iteration limits only (never wall-clock limits), so the same
profile gives the same numbers on every machine. Results are written as JSON (for the
regression check and for archiving), CSV (one row per instance and method) and a Markdown
summary (for the GitHub job summary).
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .baselines import (
    deterministic_weather_alns,
    hotel_distance_sort,
    nearest_neighbor,
    preference_greedy,
    weather_unaware_alns,
)
from .evaluation import objective, simulate
from .exact import exact_solve
from .generators import make_instance
from .models import Config
from .problem import Problem
from .replay import make_truth, run_day
from .solver import Planner, SolverConfig

PROFILES: dict[str, dict] = {
    # tiny: only used by the unit tests
    "smoke": dict(
        sizes=[8],
        seeds=2,
        weathers=["mixed"],
        iterations=80,
        exact_n=5,
        exact_seeds=2,
        replay_days=3,
        replay_n=10,
        replay_iters=60,
    ),
    # CI profile: about a minute
    "quick": dict(
        sizes=[12, 25],
        seeds=3,
        weathers=["mixed", "heavy_rain"],
        iterations=300,
        exact_n=6,
        exact_seeds=4,
        replay_days=10,
        replay_n=18,
        replay_iters=120,
    ),
    # scheduled / manual profile
    "full": dict(
        sizes=[15, 30, 60],
        seeds=6,
        weathers=["clear", "mixed", "heavy_rain"],
        iterations=1000,
        exact_n=7,
        exact_seeds=10,
        replay_days=40,
        replay_n=25,
        replay_iters=250,
    ),
}

BASELINES = [
    "preference_greedy",
    "hotel_distance_sort",
    "nearest_neighbor",
    "weather_unaware_alns",
    "deterministic_weather_alns",
]
WHADRO = "whadro_alns"
ABLATIONS = ["whadro_no_break"]
METHODS = BASELINES + [WHADRO] + ABLATIONS
LATE_WEIGHTS = (1.0, 4.0)


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.fmean(xs) if xs else float("nan")


def route_metrics(p: Problem, route: list[str]) -> dict:
    """Score a route under the true problem (full forecast ensemble, all constraints)."""
    sch = simulate(p, route, detail=True)
    if not sch.feasible:
        return {
            "feasible": False,
            "F": float("nan"),
            "utility": float("nan"),
            "compat": float("nan"),
            "travel_min": float("nan"),
            "n_stops": len(route),
        }
    pois = [s for s in sch.stops if s.kind == "poi"]
    return {
        "feasible": True,
        "F": objective(p, route, sch),
        "utility": sch.utility,
        "compat": _mean([s.compat for s in pois]) if pois else 1.0,
        "travel_min": sch.travel_min,
        "n_stops": len(pois),
    }


def _solve(p: Problem, iterations: int, seed: int) -> list[str]:
    return Planner(p, SolverConfig(iterations=iterations, seed=seed)).solve().route


def run_method(name: str, p: Problem, iterations: int, seed: int) -> list[str]:
    if name == "preference_greedy":
        return preference_greedy(p)
    if name == "hotel_distance_sort":
        return hotel_distance_sort(p)
    if name == "nearest_neighbor":
        return nearest_neighbor(p)
    if name == "weather_unaware_alns":
        return weather_unaware_alns(p, iterations, seed)
    if name == "deterministic_weather_alns":
        return deterministic_weather_alns(p, iterations, seed)
    if name == WHADRO:
        return _solve(p, iterations, seed)
    if name == "whadro_no_break":
        no_break = p.replace(config=replace(p.config, allow_break=False))
        return _solve(no_break, iterations, seed)
    raise ValueError(name)


def quality_benchmark(cfg: dict) -> dict:
    rows = []
    for n in cfg["sizes"]:
        for w in cfg["weathers"]:
            for s in range(cfg["seeds"]):
                p = make_instance(
                    n, seed=s * 1000 + n, mode="car", weather=w, with_alert=(w == "heavy_rain")
                )
                for m in METHODS:
                    t0 = time.perf_counter()
                    route = run_method(m, p, cfg["iterations"], seed=s)
                    dt = time.perf_counter() - t0
                    rows.append(
                        {
                            "n_pois": n,
                            "weather": w,
                            "seed": s,
                            "method": m,
                            "runtime_s": dt,
                            **route_metrics(p, route),
                        }
                    )
    agg = {}
    for m in METHODS:
        r = [x for x in rows if x["method"] == m]
        agg[m] = {
            "mean_F": _mean([x["F"] for x in r]),
            "mean_utility": _mean([x["utility"] for x in r]),
            "mean_compat": _mean([x["compat"] for x in r]),
            "mean_travel_min": _mean([x["travel_min"] for x in r]),
            "mean_stops": _mean([x["n_stops"] for x in r]),
            "feasible_rate": _mean([1.0 if x["feasible"] else 0.0 for x in r]),
            "mean_runtime_s": _mean([x["runtime_s"] for x in r]),
        }
    keys = sorted({(x["n_pois"], x["weather"], x["seed"]) for x in rows})
    wins = 0
    for k in keys:
        grp = {x["method"]: x["F"] for x in rows if (x["n_pois"], x["weather"], x["seed"]) == k}
        best_base = max(grp[b] for b in BASELINES)
        wins += grp[WHADRO] >= best_base - 1e-9
    by_group = {}
    for n in cfg["sizes"]:
        for w in cfg["weathers"]:
            key = f"n{n}_{w}"
            by_group[key] = {
                m: _mean(
                    [
                        x["F"]
                        for x in rows
                        if x["method"] == m and x["n_pois"] == n and x["weather"] == w
                    ]
                )
                for m in METHODS
            }
    return {
        "rows": rows,
        "aggregate": agg,
        "by_group": by_group,
        "win_rate_vs_best_baseline": wins / max(1, len(keys)),
        "n_instances": len(keys),
    }


def exact_benchmark(cfg: dict) -> dict:
    gaps, rows, violations, incomplete = [], [], 0, 0
    for s in range(cfg["exact_seeds"]):
        p = make_instance(cfg["exact_n"], seed=9000 + s, mode="car", weather="mixed")
        ex = exact_solve(p)
        plan = Planner(p, SolverConfig(iterations=cfg["iterations"], seed=s)).solve()
        gap = max(0.0, (ex.objective - plan.objective) / max(ex.objective, 1e-9))
        violations += plan.objective > ex.objective + 1e-9
        incomplete += not ex.complete
        gaps.append(gap)
        rows.append(
            {
                "seed": s,
                "exact_F": ex.objective,
                "alns_F": plan.objective,
                "gap": gap,
                "exact_nodes": ex.nodes,
            }
        )
    return {
        "n_pois": cfg["exact_n"],
        "instances": len(gaps),
        "mean_gap": _mean(gaps),
        "max_gap": max(gaps) if gaps else 0.0,
        "optimal_rate": _mean([1.0 if g < 1e-9 else 0.0 for g in gaps]),
        "heuristic_beats_exact": int(violations),
        "exact_incomplete": int(incomplete),
        "rows": rows,
    }


def replay_benchmark(cfg: dict) -> dict:
    sc = SolverConfig(iterations=cfg["replay_iters"])
    results: dict[str, list] = {"static": [], "adaptive": [], "adaptive_no_stability": []}
    for d in range(cfg["replay_days"]):
        p = make_instance(cfg["replay_n"], seed=5000 + d, mode="car", weather="mixed")
        truth = make_truth(p, d)
        known = [a for a in truth.alerts if a.issued_min <= p.config.day_start_min]
        plan = Planner(p.replace(alerts=p.alerts + known), sc).solve()
        results["static"].append(run_day(p, truth, "static", solver=sc, plan=plan))
        results["adaptive"].append(run_day(p, truth, "adaptive", solver=sc, plan=plan, mu=0.3))
        results["adaptive_no_stability"].append(
            run_day(p, truth, "adaptive", solver=sc, plan=plan, mu=0.0)
        )
    out: dict = {"days": cfg["replay_days"], "n_pois": cfg["replay_n"], "policies": {}}
    for name, rs in results.items():
        entry = {
            "mean_utility": _mean([r.utility for r in rs]),
            "mean_travel_min": _mean([r.travel_min for r in rs]),
            "mean_skipped": _mean([len(r.skipped) for r in rs]),
            "mean_late_min": _mean([r.late_min for r in rs]),
            "mean_replans": _mean([r.replans for r in rs]),
            "mean_stability_delta": _mean([r.mean_stability for r in rs if r.replans]),
        }
        for lw in LATE_WEIGHTS:
            entry[f"mean_objective_late{lw:g}"] = _mean([r.objective_with(lw) for r in rs])
        out["policies"][name] = entry
    for lw in LATE_WEIGHTS:
        diffs = [
            a.objective_with(lw) - b.objective_with(lw)
            for a, b in zip(results["adaptive"], results["static"], strict=True)
        ]
        out[f"adaptive_vs_static_late{lw:g}"] = {
            "wins": sum(d > 1e-9 for d in diffs),
            "losses": sum(d < -1e-9 for d in diffs),
            "ties": sum(abs(d) <= 1e-9 for d in diffs),
        }
    return out


def _git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:12]
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


def run_benchmark(profile: str = "quick") -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    cfg = PROFILES[profile]
    t0 = time.perf_counter()
    quality = quality_benchmark(cfg)
    exact = exact_benchmark(cfg)
    replay = replay_benchmark(cfg)
    return {
        "meta": {
            "profile": profile,
            "whadro_version": __version__,
            "git_sha": _git_sha(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_runtime_s": round(time.perf_counter() - t0, 1),
        },
        "config": cfg,
        "quality": quality,
        "exact": exact,
        "replay": replay,
    }


def _f(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def summary_markdown(res: dict) -> str:
    q, ex, rp, meta = res["quality"], res["exact"], res["replay"], res["meta"]
    lines = [
        f"## WHADRO benchmark ({meta['profile']})",
        "",
        f"`{meta['git_sha']}` | Python {meta['python']} | {meta['timestamp_utc']} | "
        f"{meta['total_runtime_s']} s",
        "",
        "### Plan quality (objective F under the true forecast; higher is better)",
        "",
        "| Method | mean F | utility | weather compat | travel min | stops | feasible |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, a in q["aggregate"].items():
        lines.append(
            f"| {m} | {_f(a['mean_F'])} | {_f(a['mean_utility'])} | {_f(a['mean_compat'])} | "
            f"{_f(a['mean_travel_min'], 1)} | {_f(a['mean_stops'], 1)} | {a['feasible_rate']:.0%} |"
        )
    lines += [
        "",
        f"WHADRO matches or beats the best baseline on {q['win_rate_vs_best_baseline']:.0%} of "
        f"{q['n_instances']} instances.",
        "",
        f"### Optimality gap ({ex['n_pois']} POIs, {ex['instances']} instances)",
        "",
        f"Mean gap {ex['mean_gap']:.2%}, max {ex['max_gap']:.2%}, optimal on "
        f"{ex['optimal_rate']:.0%}; heuristic better than exact (must be 0): "
        f"{ex['heuristic_beats_exact']}.",
        "",
        f"### Replay: static vs adaptive ({rp['days']} simulated days, {rp['n_pois']} POIs)",
        "",
        "| Policy | utility | skipped stops | late min | replans | stability Δ "
        "| composite (late=1) | composite (late=4) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, a in rp["policies"].items():
        lines.append(
            f"| {name} | {_f(a['mean_utility'])} | {_f(a['mean_skipped'], 2)} | "
            f"{_f(a['mean_late_min'], 1)} | {_f(a['mean_replans'], 2)} | "
            f"{_f(a['mean_stability_delta'], 2)} | {_f(a['mean_objective_late1'])} | "
            f"{_f(a['mean_objective_late4'])} |"
        )
    for lw in LATE_WEIGHTS:
        d = rp[f"adaptive_vs_static_late{lw:g}"]
        lines.append(
            f"\nAdaptive vs static at lateness weight {lw:g}: "
            f"{d['wins']} wins, {d['losses']} losses, {d['ties']} ties."
        )
    lines += [
        "",
        "Composite = utility - beta*travel/Tref - weight*late_hours. The result depends on how "
        "heavily lateness is priced, so read the separate columns too.",
        "",
    ]
    return "\n".join(lines)


def write_results(res: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "results.json",
        "csv": out / "results.csv",
        "summary": out / "summary.md",
    }
    paths["json"].write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    rows = res["quality"]["rows"]
    with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    paths["summary"].write_text(summary_markdown(res), encoding="utf-8")
    return paths


def main(profile: str, out_dir: str) -> int:
    res = run_benchmark(profile)
    paths = write_results(res, out_dir)
    print(summary_markdown(res))
    for k, v in paths.items():
        print(f"wrote {k}: {v}", file=sys.stderr)
    return 0


_ = Config  # re-exported for convenience in notebooks
