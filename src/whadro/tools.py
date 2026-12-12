"""LLM-facing tool functions: plain Python, JSON in / JSON out, no framework required.

The MCP server, the CLI and any function-calling loop all go through ``call_tool``. Plans are
kept in an in-memory session store so ``replan_itinerary`` and ``explain_plan`` only need a
``plan_id``.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .evaluation import objective, simulate
from .explain import explain_plan as _explain
from .explain import fmt_time
from .models import BREAK, HOTEL_ID, POI, Config, Hotel, SafetyAlert
from .problem import Problem
from .replan import (
    ExecState,
    TriggerConfig,
    build_state_problem,
    check_triggers,
    replan,
)
from .solver import Plan, Planner, SolverConfig
from .travel import HaversineTravel, MatrixTravel, ScaledTravel
from .weather import (
    PRESETS,
    Forecast,
    WeatherScenario,
    forecast_from_dict,
    preset_forecast,
)


class ToolError(ValueError):
    """Raised for invalid tool input; the message is meant to be shown to the LLM."""


# ---------------------------------------------------------------------------- parsing helpers
def parse_time(value: Any, field_name: str = "time") -> int:
    """'HH:MM' (or an integer number of minutes) -> minutes after midnight."""
    if isinstance(value, bool):
        raise ToolError(f"{field_name}: expected HH:MM")
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            h, m = int(parts[0]), int(parts[1])
            if 0 <= h < 24 and 0 <= m < 60:
                return h * 60 + m
    raise ToolError(f"{field_name}: expected HH:MM, got {value!r}")


def _num(d: dict, key: str, default: float | None = None) -> float:
    v = d.get(key, default)
    if v is None:
        raise ToolError(f"missing required number {key!r}")
    try:
        return float(v)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{key!r} must be a number, got {v!r}") from exc


def _parse_alerts(items: list[dict] | None, day_start: int) -> list[SafetyAlert]:
    out = []
    for i, a in enumerate(items or []):
        try:
            out.append(
                SafetyAlert(
                    parse_time(a["start"], f"alerts[{i}].start"),
                    parse_time(a["end"], f"alerts[{i}].end"),
                    parse_time(a.get("issued", day_start), f"alerts[{i}].issued"),
                    str(a.get("label", "")),
                )
            )
        except KeyError as exc:
            raise ToolError(f"alerts[{i}] needs 'start' and 'end'") from exc
        except ValueError as exc:
            raise ToolError(f"alerts[{i}]: {exc}") from exc
    return out


def spec_to_problem(spec: dict) -> Problem:
    """Turn a JSON plan specification (see ``tool_schemas.PLAN_SPEC_SCHEMA``) into a Problem."""
    if not isinstance(spec, dict):
        raise ToolError("spec must be an object")
    hotel_d = spec.get("hotel")
    if not isinstance(hotel_d, dict):
        raise ToolError("spec.hotel with lat and lon is required")
    hotel = Hotel(_num(hotel_d, "lat"), _num(hotel_d, "lon"), str(hotel_d.get("name", "Hotel")))
    raw = spec.get("pois")
    if not isinstance(raw, list) or not raw:
        raise ToolError("spec.pois must be a non-empty list")
    if len(raw) > 300:
        raise ToolError("at most 300 POIs are supported per request")

    pois: list[POI] = []
    for i, d in enumerate(raw):
        try:
            pois.append(
                POI(
                    id=str(d.get("id", f"p{i:02d}")),
                    name=str(d.get("name", f"POI {i}")),
                    lat=_num(d, "lat"),
                    lon=_num(d, "lon"),
                    quality=_num(d, "quality", 0.5),
                    user_match=_num(d, "user_match", 0.5),
                    category_fit=_num(d, "category_fit", 0.5),
                    open_min=parse_time(d.get("open", "09:00"), f"pois[{i}].open"),
                    close_min=parse_time(d.get("close", "18:00"), f"pois[{i}].close"),
                    duration_min=int(_num(d, "duration_min", 60)),
                    outdoor=bool(d.get("outdoor", False)),
                    sensitivity={k: float(v) for k, v in (d.get("sensitivity") or {}).items()},
                    mandatory=bool(d.get("mandatory", False)),
                    category=str(d.get("category", "")),
                )
            )
        except ToolError:
            raise
        except (ValueError, TypeError, AttributeError) as exc:
            raise ToolError(f"pois[{i}]: {exc}") from exc

    day_start = parse_time(spec.get("day_start", "09:00"), "day_start")
    day_end = parse_time(spec.get("day_end", "19:00"), "day_end")
    overrides: dict[str, Any] = {"day_start_min": day_start, "day_end_min": day_end}
    if "risk_aversion" in spec:
        overrides["risk_aversion"] = _num(spec, "risk_aversion")
    if "allow_hotel_break" in spec:
        overrides["allow_break"] = bool(spec["allow_hotel_break"])
    if "break_min" in spec:
        overrides["break_min"] = int(_num(spec, "break_min"))
    if "fatigue_limit_min" in spec:
        overrides["fatigue_limit_min"] = int(_num(spec, "fatigue_limit_min"))
    try:
        config = Config(**overrides)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    w = spec.get("weather", "clear")
    try:
        if isinstance(w, str):
            forecast = preset_forecast(w)
        elif isinstance(w, dict):
            forecast = forecast_from_dict(w)
        else:
            raise ToolError(f"weather must be a preset ({', '.join(PRESETS)}) or an object")
    except ValueError as exc:
        raise ToolError(f"weather: {exc}") from exc

    coords = {HOTEL_ID: (hotel.lat, hotel.lon)}
    coords.update({q.id: (q.lat, q.lon) for q in pois})
    tm = spec.get("travel_matrix")
    try:
        if tm:
            ids = list(tm["ids"])
            missing = [k for k in coords if k not in ids]
            if missing:
                raise ToolError(f"travel_matrix.ids is missing {missing[:5]}")
            travel = MatrixTravel(ids, tm["minutes"], tm.get("km"))
        else:
            travel = HaversineTravel(coords, str(spec.get("mode", "walk")))
    except KeyError as exc:
        raise ToolError(f"travel_matrix needs {exc}") from exc
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    return Problem(
        hotel=hotel,
        pois=pois,
        travel=travel,
        forecast=forecast,
        config=config,
        alerts=_parse_alerts(spec.get("alerts"), day_start),
    )


# ---------------------------------------------------------------------------- sessions
@dataclass
class Session:
    base: Problem  # the full-day problem
    problem: Problem  # the problem that produced ``plan`` (changes on replan)
    plan: Plan
    version: int = 1
    forecast: Forecast | None = None
    alerts: list[SafetyAlert] = field(default_factory=list)
    closed: set[str] = field(default_factory=set)
    visited: list[str] = field(default_factory=list)
    travel_scale: float = 1.0
    seed: int = 0
    break_used: bool = False
    rest_end: float = 0.0


_SESSIONS: OrderedDict[str, Session] = OrderedDict()
MAX_SESSIONS = 200


def _store(plan_id: str, session: Session) -> None:
    _SESSIONS[plan_id] = session
    _SESSIONS.move_to_end(plan_id)
    while len(_SESSIONS) > MAX_SESSIONS:
        _SESSIONS.popitem(last=False)


def _get(plan_id: str) -> Session:
    s = _SESSIONS.get(plan_id)
    if s is None:
        raise ToolError(f"unknown plan_id {plan_id!r}; call plan_itinerary first")
    return s


def clear_sessions() -> None:
    _SESSIONS.clear()


# ---------------------------------------------------------------------------- output helpers
def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def _plan_dict(problem: Problem, plan: Plan, plan_id: str, version: int) -> dict:
    stops = []
    for s in plan.schedule.stops:
        if s.kind == "break":
            stops.append(
                {
                    "kind": "break",
                    "node": HOTEL_ID,
                    "arrive": fmt_time(s.arrival),
                    "leave": fmt_time(s.end),
                }
            )
            continue
        q = problem.poi(s.node)
        stops.append(
            {
                "kind": "poi",
                "node": s.node,
                "name": q.name,
                "arrive": fmt_time(s.arrival),
                "start": fmt_time(s.start),
                "end": fmt_time(s.end),
                "wait_min": _r(s.wait, 1),
                "score": _r(s.score),
                "weather_compat": _r(s.compat),
                "outdoor": q.outdoor,
            }
        )
    sch = plan.schedule
    return {
        "plan_id": plan_id,
        "version": version,
        "summary": {
            "objective": _r(plan.objective),
            "total_score": _r(sch.utility),
            "travel_min": _r(sch.travel_min, 1),
            "travel_km": _r(sch.km, 1),
            "wait_min": _r(sch.wait_min, 1),
            "n_stops": len(plan.pois),
            "uses_hotel_break": plan.uses_break,
            "back_at_hotel": fmt_time(sch.end_time),
        },
        "stops": stops,
        "route": list(plan.route),
        "impossible_today": [
            {"node": k, "name": problem.poi(k).name, "reason": v} for k, v in plan.excluded.items()
        ],
        "unmet_mandatory": [
            q.id for q in problem.pois if q.mandatory and q.id not in set(plan.route)
        ],
    }


# ---------------------------------------------------------------------------- tools
def plan_itinerary(spec: dict) -> dict:
    problem = spec_to_problem(spec)
    iterations = int(spec.get("iterations", 1200)) if isinstance(spec, dict) else 1200
    seed = int(spec.get("seed", 0)) if isinstance(spec, dict) else 0
    plan = Planner(problem, SolverConfig(iterations=iterations, seed=seed)).solve()
    digest = hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:10]
    plan_id = f"plan-{digest}"
    _store(
        plan_id,
        Session(
            base=problem,
            problem=problem,
            plan=plan,
            seed=seed,
            rest_end=float(problem.config.day_start_min),
        ),
    )
    return _plan_dict(problem, plan, plan_id, 1)


def get_weather_risk(spec: dict) -> dict:
    problem = spec_to_problem(spec)
    out = []
    for q in problem.pois:
        slots = []
        s = q.open_min
        while s + q.duration_min <= q.close_min:
            slots.append(
                {
                    "start": fmt_time(s),
                    "risk_adjusted_compat": _r(problem.scores.compat(q, s)),
                    "expected_compat": _r(problem.scores.expected_compat(q, s)),
                }
            )
            s += 60
        best = max(slots, key=lambda x: x["risk_adjusted_compat"]) if slots else None
        out.append(
            {
                "node": q.id,
                "name": q.name,
                "outdoor": q.outdoor,
                "best_start": best["start"] if best else None,
                "slots": slots,
            }
        )
    return {"pois": out}


def explain_plan(plan_id: str) -> dict:
    s = _get(plan_id)
    return _explain(s.problem, s.plan)


def replan_itinerary(
    plan_id: str,
    current_node: str,
    current_time: str,
    visited: list[str] | None = None,
    observed_weather: dict | None = None,
    new_alerts: list[dict] | None = None,
    closed_poi_ids: list[str] | None = None,
    travel_slowdown: float | None = None,
    stability_weight: float = 0.3,
    iterations: int = 500,
    seed: int | None = None,
    force: bool = False,
) -> dict:
    sess = _get(plan_id)
    base = sess.base
    now = float(parse_time(current_time, "current_time"))
    if current_node != HOTEL_ID and current_node not in {q.id for q in base.pois}:
        raise ToolError(f"current_node {current_node!r} is neither HOTEL nor a known POI id")
    known = {q.id for q in base.pois}
    for v in list(visited or []) + list(closed_poi_ids or []):
        if v not in known:
            raise ToolError(f"unknown POI id {v!r}")

    # merge what we learned into the session
    for v in visited or []:
        if v not in sess.visited:
            sess.visited.append(v)
    if current_node != HOTEL_ID and current_node not in sess.visited:
        sess.visited.append(current_node)
    sess.closed |= set(closed_poi_ids or [])
    sess.alerts += _parse_alerts(new_alerts, base.config.day_start_min)
    if travel_slowdown is not None:
        sess.travel_scale = float(travel_slowdown)
    forecast = sess.forecast or base.forecast
    if observed_weather:
        try:
            obs = WeatherScenario(1.0, observed_weather.get("hourly", {}), "observed")
        except ValueError as exc:
            raise ToolError(f"observed_weather: {exc}") from exc
        forecast = forecast.condition_on(obs, int(now // 60))
    sess.forecast = forecast

    # what remains of the previous plan, and has the break been taken already?
    prev = sess.plan
    break_end = max(
        (s.end for s in prev.schedule.stops if s.kind == "break" and s.end <= now + 1e-6),
        default=None,
    )
    if break_end is not None:
        sess.break_used = True
        sess.rest_end = break_end
    remaining_old = [x for x in prev.route if x not in sess.visited]
    if sess.break_used:
        remaining_old = [x for x in remaining_old if x != BREAK]
    state = ExecState(current_node, now, list(sess.visited), sess.break_used, sess.rest_end)
    travel = (
        base.travel
        if abs(sess.travel_scale - 1.0) < 1e-9
        else ScaledTravel(base.travel, sess.travel_scale)
    )
    upd = build_state_problem(
        base,
        state,
        forecast=forecast,
        alerts=base.alerts + sess.alerts,
        closed=sess.closed,
        travel=travel,
        remaining_old=remaining_old,
        mu=stability_weight,
    )
    planned_scores = {s.node: s.score for s in prev.schedule.stops if s.kind == "poi"}
    reasons = check_triggers(upd, remaining_old, planned_scores, None, TriggerConfig())
    if travel_slowdown is not None and abs(travel_slowdown - 1.0) > TriggerConfig().theta_t:
        reasons.insert(0, f"travel is {travel_slowdown:.2f}x the planned time")
    if closed_poi_ids and any(c in remaining_old for c in closed_poi_ids):
        reasons.append("a planned POI is closed")

    if not reasons and not force:
        sch = simulate(upd, remaining_old, detail=True)
        keep = Plan(list(remaining_old), objective(upd, remaining_old, sch), sch)
        out = _plan_dict(upd, keep, plan_id, sess.version)
        return {
            "replanned": False,
            "reasons": [],
            "message": "No significant change; the remaining plan still works.",
            "plan": out,
        }

    new = replan(upd, SolverConfig(iterations=iterations, seed=sess.seed if seed is None else seed))
    old_p = [x for x in remaining_old if x != BREAK]
    new_p = new.pois
    changes = {
        "dropped": [x for x in old_p if x not in new_p],
        "added": [x for x in new_p if x not in old_p],
        "reordered": [x for x in new_p if x in old_p] != [x for x in old_p if x in new_p],
        "break_changed": (BREAK in remaining_old) != (BREAK in new.route),
    }
    sess.problem, sess.plan = upd, new
    sess.version += 1
    return {
        "replanned": True,
        "reasons": reasons or ["forced replan"],
        "changes": changes,
        "plan": _plan_dict(upd, new, plan_id, sess.version),
    }


TOOLS = {
    "plan_itinerary": plan_itinerary,
    "replan_itinerary": replan_itinerary,
    "get_weather_risk": get_weather_risk,
    "explain_plan": explain_plan,
}


def call_tool(name: str, arguments: dict | None) -> dict:
    """Dispatch by name; raises ToolError for unknown tools or bad input."""
    fn = TOOLS.get(name)
    if fn is None:
        raise ToolError(f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    args = dict(arguments or {})
    try:
        return fn(**args)
    except TypeError as exc:
        raise ToolError(f"bad arguments for {name}: {exc}") from exc


def safe_call_tool(name: str, arguments: dict | None) -> dict:
    """Like ``call_tool`` but returns ``{"error": ...}`` instead of raising (for LLM loops)."""
    try:
        return call_tool(name, arguments)
    except ToolError as exc:
        return {"error": str(exc)}


__all__ = [
    "TOOLS",
    "ToolError",
    "call_tool",
    "clear_sessions",
    "explain_plan",
    "get_weather_risk",
    "parse_time",
    "plan_itinerary",
    "replan_itinerary",
    "safe_call_tool",
    "spec_to_problem",
]
