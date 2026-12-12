"""Regression gate: compare a benchmark run with a stored baseline.

Two kinds of checks:

* invariants that must hold for any correct build (every plan feasible, ALNS never better than
  the exact optimum, WHADRO at least as good as every baseline on average, small optimality gap);
* drift checks against ``benchmarks/baseline_<profile>.json`` (WHADRO quality must not drop).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .benchmark import BASELINES, WHADRO

MAX_MEAN_GAP = 0.05


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def baseline_from_results(res: dict) -> dict:
    """Keep only what the drift checks need (aggregates, no per-instance rows)."""
    return {
        "meta": {
            "profile": res["meta"]["profile"],
            "whadro_version": res["meta"]["whadro_version"],
        },
        "quality": {
            "aggregate": res["quality"]["aggregate"],
            "win_rate_vs_best_baseline": res["quality"]["win_rate_vs_best_baseline"],
        },
        "exact": {k: v for k, v in res["exact"].items() if k != "rows"},
        "replay": res["replay"],
    }


def compare(res: dict, baseline: dict | None, tolerance: float = 0.03) -> list[Check]:
    checks: list[Check] = []
    agg = res["quality"]["aggregate"]

    bad = [m for m, a in agg.items() if a["feasible_rate"] < 1.0]
    checks.append(
        Check("all plans feasible", not bad, f"infeasible methods: {bad}" if bad else "ok")
    )

    best_name = max(BASELINES, key=lambda m: agg[m]["mean_F"])
    best = agg[best_name]["mean_F"]
    ours = agg[WHADRO]["mean_F"]
    slack = tolerance * max(abs(best), 0.5)
    checks.append(
        Check(
            f"WHADRO >= best baseline (mean F, {tolerance:.0%} slack)",
            ours >= best - slack,
            f"{WHADRO} {ours:.3f} vs {best_name} {best:.3f}",
        )
    )

    ex = res["exact"]
    checks.append(
        Check(
            "ALNS never beats the exact optimum",
            ex["heuristic_beats_exact"] == 0,
            f"violations: {ex['heuristic_beats_exact']}",
        )
    )
    checks.append(
        Check(
            f"mean optimality gap <= {MAX_MEAN_GAP:.0%}",
            ex["mean_gap"] <= MAX_MEAN_GAP,
            f"mean gap {ex['mean_gap']:.2%} (max {ex['max_gap']:.2%})",
        )
    )
    checks.append(
        Check(
            "exact search completed",
            ex["exact_incomplete"] == 0,
            f"incomplete: {ex['exact_incomplete']}",
        )
    )

    if baseline is None:
        checks.append(Check("drift checks vs baseline", True, "skipped: no baseline file given"))
        return checks
    if baseline["meta"]["profile"] != res["meta"]["profile"]:
        checks.append(
            Check(
                "baseline profile matches",
                False,
                f"{baseline['meta']['profile']} vs {res['meta']['profile']}",
            )
        )
        return checks

    base_f = baseline["quality"]["aggregate"][WHADRO]["mean_F"]
    floor = base_f - tolerance * max(abs(base_f), 0.5)
    checks.append(
        Check(
            f"{WHADRO} mean F within {tolerance:.0%} of baseline",
            ours >= floor,
            f"{ours:.3f} vs baseline {base_f:.3f} (floor {floor:.3f})",
        )
    )
    base_gap = baseline["exact"]["mean_gap"]
    checks.append(
        Check(
            "optimality gap not worse than baseline + 2 pts",
            ex["mean_gap"] <= base_gap + 0.02,
            f"{ex['mean_gap']:.2%} vs baseline {base_gap:.2%}",
        )
    )
    key = "mean_objective_late4"
    cur = res["replay"]["policies"]["adaptive"][key]
    old = baseline["replay"]["policies"]["adaptive"][key]
    floor = old - tolerance * max(abs(old), 0.5)
    checks.append(
        Check(
            f"adaptive replay composite within {tolerance:.0%} of baseline",
            cur >= floor,
            f"{cur:.3f} vs baseline {old:.3f}",
        )
    )
    return checks


def report(checks: list[Check]) -> str:
    lines = ["| Check | Result | Detail |", "| --- | --- | --- |"]
    for c in checks:
        lines.append(f"| {c.name} | {'PASS' if c.ok else 'FAIL'} | {c.detail} |")
    return "\n".join(lines)


def run(
    results_path: str, baseline_path: str | None, tolerance: float, update_baseline: bool = False
) -> int:
    res = json.loads(Path(results_path).read_text(encoding="utf-8"))
    if update_baseline:
        if not baseline_path:
            raise SystemExit("--update-baseline needs --baseline PATH")
        Path(baseline_path).write_text(
            json.dumps(baseline_from_results(res), indent=2, default=float) + "\n", encoding="utf-8"
        )
        print(f"baseline written to {baseline_path}")
        return 0
    baseline = None
    if baseline_path and Path(baseline_path).exists():
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    checks = compare(res, baseline, tolerance)
    print(report(checks))
    return 0 if all(c.ok for c in checks) else 1
