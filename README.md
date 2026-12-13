# WHADRO v2

Weather-uncertainty-aware, **H**otel-**A**nchored **D**ynamic **R**oute **O**ptimization for one-day
tourist itineraries. This repository is the reference implementation of the method described in the
WHADRO v2 draft paper: a time-dependent orienteering problem with time windows (TD-OPTW), solved with
Adaptive Large Neighborhood Search (ALNS), plus event-triggered replanning with a plan-stability penalty.

- **Solver** (pure Python, no runtime dependencies): `src/whadro/`
- **LLM / agent integration**: MCP server, function-calling schemas, tool layer
- **Tests + CI**: pytest suite, GitHub Actions, benchmark regression gate, stored benchmark results

> Status: research code. Everything here is tested on synthetic instances. The method has **not**
> been validated on real tourist data yet (see [Limitations](#limitations)).

## Install

```bash
git clone kianaaa19/whadro && cd whadro
pip install -e ".[dev,mcp]"      # dev = tests/lint, mcp = MCP server, llm = anthropic SDK example
whadro demo                      # plans a synthetic day and prints the schedule
```

## How it works

| Stage | What happens | Code |
| --- | --- | --- |
| Filter | Drop POIs that are impossible on their own (closed, unreachable, closed by the clock) | `solver.Planner.__init__` |
| Weather score | `S = R · ((1-λ)·E[W] + λ·CVaR_α[W])`, `W = Π(1 - sensitivityₖ · φ(intensityₖ))`, averaged over the visit window; forecast is an ensemble of scenarios | `weather.py` |
| Constraints | Time windows, safety alerts (outdoor POIs), day end, fatigue limit, max wait; one optional hotel break | `evaluation.simulate` |
| Objective | `F = Σ S̃ − β·travel/T_ref − ρ·wait/T_ref − μ·Δ(plan, old plan) − penalty·missing_mandatory` | `evaluation.objective` |
| Optimise | Greedy start, then ALNS (random / worst / related / weather-risk removal; greedy / regret-2 / noisy / weather-aware insertion; joint "POI + hotel break" move; polish by relocate/swap/2-opt) | `solver.py` |
| Replan | Trigger on travel deviation, infeasibility (alert, closure, delay) or worse weather outlook; re-solve from the current position, visited POIs frozen, `μ>0` | `replan.py` |
| Verify | Exact DFS solver for small instances (optimality gap), baselines, static-vs-adaptive replay | `exact.py`, `baselines.py`, `replay.py` |

Travel times come from `HaversineTravel` (straight line × 1.3 with a FIFO speed profile) or from a real
routing engine: pass a `travel_matrix` (e.g. from OSRM/Valhalla) and the solver uses it instead.

## Attach it to an LLM / agent

The solver is deterministic and tested. The LLM should **call** it, not imitate it: it turns the
traveler's request into a structured spec, calls the tool, and explains the result.

| Option | When to use | How |
| --- | --- | --- |
| **MCP server** (recommended) | Claude Desktop, Claude Code, any MCP client | `whadro-mcp` (stdio) |
| **Function calling** | Your own app and agent loop | `whadro.tool_schemas.TOOL_DEFINITIONS` + `whadro.tools.safe_call_tool` |
| Prompt only | Not recommended: no guarantees on hours, travel times or fatigue | – |

**MCP.** Add to your client config (`examples/mcp_config.json`) or run
`claude mcp add whadro -- whadro-mcp` in Claude Code:

```json
{ "mcpServers": { "whadro": { "command": "whadro-mcp" } } }
```

Tools: `plan_itinerary`, `replan_itinerary`, `get_weather_risk`, `explain_plan`. Plans live in memory
under a `plan_id`; replanning only needs that id plus what changed. The server works with both the
1.x (`FastMCP`) and 2.x (`MCPServer`) Python SDKs; CI tests both.

**Function calling.** See `examples/llm_agent.py` (tool-use loop with the Anthropic SDK; needs an API
key, so it is not run in CI). `python -m whadro.cli schema` prints the tool definitions as JSON.

**Plain Python.**

```python
from whadro import tools

plan = tools.plan_itinerary(spec)  # spec: see examples/plan_spec.json
tools.replan_itinerary(
    plan["plan_id"], "HOTEL", "12:30", new_alerts=[{"start": "14:00", "end": "19:00"}]
)
```

Real forecasts: `whadro.openmeteo.from_open_meteo` converts an Open-Meteo hourly response into a
scenario (the live HTTP call is not covered by CI; check field names against their docs).

## Tests and CI

```bash
pytest                     # unit, property-style, exact-solver and MCP end-to-end tests
ruff check . && ruff format --check .
whadro benchmark --profile quick --out benchmark-results
whadro check --results benchmark-results/results.json --baseline benchmarks/baseline_quick.json
```

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | push, PR | lint; tests on Python 3.10–3.13; MCP SDK 1.x and 2.x compatibility; **quick benchmark gate** (fails on regression); uploads reports as artifacts |
| `benchmark.yml` | weekly + manual | runs `quick` or `full`, checks invariants and drift, uploads results (90 days) and commits them to the `benchmark-history` branch |

**Reusing results.** Each benchmark run produces `results.json` (all aggregates plus per-instance rows),
`results.csv` (one row per instance and method) and `summary.md`. On GitHub they are available as
workflow artifacts and permanently on the `benchmark-history` branch (`latest-<profile>.json`,
`runs/<timestamp>-<profile>-<sha>.json`). `whadro check --baseline <any results.json>` compares a new run to
an older one, and `--update-baseline` rewrites `benchmarks/baseline_<profile>.json` after an intended change.

The gate checks invariants (every plan feasible, ALNS never better than the exact optimum, mean optimality
gap ≤ 5 %, WHADRO not worse than the best baseline) and drift (WHADRO quality, optimality gap and adaptive
replay within 3 % of the stored baseline). Benchmarks use iteration limits only, so the same profile gives the
same numbers; the gate runs on one Python version (3.12) because random streams could differ between versions.

### Benchmark snapshot (profile `quick`, synthetic data)

| Method | mean F | weather compat | stops |
| --- | ---: | ---: | ---: |
| preference_greedy | 0.754 | 0.63 | 3.3 |
| hotel_distance_sort | 1.352 | 0.77 | 4.5 |
| nearest_neighbor | 1.206 | 0.70 | 4.3 |
| weather_unaware_alns | 2.068 | 0.71 | 7.0 |
| deterministic_weather_alns | 2.621 | 0.93 | 6.3 |
| **whadro_alns** | **2.633** | 0.92 | 6.4 |
| whadro_no_break (ablation) | 2.146 | 0.90 | 4.9 |

Read honestly: weather-aware scoring and the hotel break give large gains over simple baselines. Handling
forecast uncertainty (WHADRO vs the deterministic-forecast ablation) adds only about 0.5 % here. In the
replay, adaptive replanning removes most skipped stops and lateness but trades some utility, so whether it
beats a static plan depends on how lateness is priced; both composites are reported. Sample sizes in `quick`
are small (12 plan instances, 10 replay days); use `--profile full` for firmer numbers.

## Limitations

- Synthetic benchmarks only. Real POI data (OpenStreetMap, Flickr trajectories), real routing and archived
  ensemble forecasts still need to be plugged in, and the weather sensitivities are hand-set, not calibrated.
- ALNS is a heuristic. On 6-POI instances it is within 0.6 % of optimal on average, but a hard instance
  needed ~3000 iterations to reach the optimum. No guarantee on larger instances.
- No NSGA-II baseline or Pareto analysis yet, and no multi-day planning; one day per call.
- The replay assumes a calibrated forecast (reality is drawn from the forecast ensemble).
- A published related paper (Li and Choi, *Mathematics* 14(11), 1949, 2026) already covers weather-adaptive
  itinerary scoring with a genetic algorithm; the contribution here is the combination (uncertainty-aware
  scoring, hotel break, stability-penalised replanning), which must be shown by ablations on real data.

## Layout

```
src/whadro/   models, weather, travel, problem, evaluation, solver, exact, baselines,
              replan, replay, explain, openmeteo, tools, tool_schemas, mcp_server,
              benchmark, regression, generators, cli
tests/        pytest suite (incl. MCP end-to-end)
benchmarks/   baseline_quick.json (regression baseline)
examples/     plan_spec.json, llm_agent.py, mcp_config.json
.github/      workflows: ci.yml, benchmark.yml
```
