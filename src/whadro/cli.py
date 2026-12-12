"""Command line interface: ``whadro demo | plan | schema | benchmark | check | mcp``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import benchmark, regression, tools
from .explain import fmt_time
from .generators import small_demo
from .solver import Planner, SolverConfig
from .tool_schemas import TOOL_DEFINITIONS


def _print_plan(problem, plan) -> None:
    print(
        f"objective {plan.objective:.3f}, back at hotel {fmt_time(plan.schedule.end_time)}, "
        f"travel {plan.schedule.travel_min:.0f} min"
    )
    print(f"{'arrive':>6} {'start':>6} {'end':>6}  {'compat':>6}  stop")
    for s in plan.schedule.stops:
        if s.kind == "break":
            print(f"{fmt_time(s.arrival):>6} {'':>6} {fmt_time(s.end):>6}  {'':>6}  HOTEL BREAK")
            continue
        q = problem.poi(s.node)
        tag = "outdoor" if q.outdoor else "indoor"
        print(
            f"{fmt_time(s.arrival):>6} {fmt_time(s.start):>6} {fmt_time(s.end):>6}  "
            f"{s.compat:>6.2f}  {q.name} ({tag})"
        )
    if plan.excluded:
        print("impossible today:", ", ".join(f"{k} ({v})" for k, v in plan.excluded.items()))


def cmd_demo(args: argparse.Namespace) -> int:
    problem = small_demo()
    plan = Planner(problem, SolverConfig(iterations=args.iterations, seed=args.seed)).solve()
    _print_plan(problem, plan)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    with open(args.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        out = tools.plan_itinerary(spec)
    except tools.ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


def cmd_schema(_: argparse.Namespace) -> int:
    print(json.dumps(TOOL_DEFINITIONS, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    return benchmark.main(args.profile, args.out)


def cmd_check(args: argparse.Namespace) -> int:
    return regression.run(args.results, args.baseline, args.tolerance, args.update_baseline)


def cmd_mcp(_: argparse.Namespace) -> int:
    from . import mcp_server

    mcp_server.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="whadro", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="plan a synthetic demo day")
    d.add_argument("--iterations", type=int, default=800)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    p = sub.add_parser("plan", help="plan from a JSON spec file")
    p.add_argument("spec")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_plan)

    s = sub.add_parser("schema", help="print the LLM tool definitions as JSON")
    s.set_defaults(fn=cmd_schema)

    b = sub.add_parser("benchmark", help="run a benchmark profile")
    b.add_argument("--profile", default="quick", choices=sorted(benchmark.PROFILES))
    b.add_argument("--out", default="benchmark-results")
    b.set_defaults(fn=cmd_benchmark)

    c = sub.add_parser("check", help="regression check of benchmark results vs a baseline")
    c.add_argument("--results", required=True)
    c.add_argument("--baseline")
    c.add_argument("--tolerance", type=float, default=0.03)
    c.add_argument("--update-baseline", action="store_true")
    c.set_defaults(fn=cmd_check)

    m = sub.add_parser("mcp", help="run the MCP server on stdio")
    m.set_defaults(fn=cmd_mcp)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
