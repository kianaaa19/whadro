import json

import pytest
from jsonschema import Draft202012Validator

from whadro import tools
from whadro.tool_schemas import PLAN_SPEC_SCHEMA, TOOL_DEFINITIONS

SPEC = {
    "hotel": {"lat": 35.0, "lon": 135.0, "name": "Test Hotel"},
    "day_start": "09:00",
    "day_end": "19:00",
    "mode": "car",
    "weather": "mixed",
    "iterations": 200,
    "pois": [
        {
            "id": "museum",
            "name": "City Museum",
            "lat": 35.01,
            "lon": 135.01,
            "quality": 0.9,
            "user_match": 0.8,
            "open": "09:00",
            "close": "17:00",
            "duration_min": 90,
        },
        {
            "id": "park",
            "name": "Central Park",
            "lat": 35.02,
            "lon": 135.0,
            "quality": 0.8,
            "user_match": 0.7,
            "outdoor": True,
            "open": "08:00",
            "close": "20:00",
            "duration_min": 60,
        },
        {
            "id": "mall",
            "name": "Mall",
            "lat": 34.99,
            "lon": 135.02,
            "quality": 0.6,
            "open": "10:00",
            "close": "20:00",
            "duration_min": 60,
        },
        {
            "id": "beach",
            "name": "Beach",
            "lat": 35.05,
            "lon": 135.05,
            "outdoor": True,
            "quality": 0.9,
            "open": "08:00",
            "close": "19:00",
            "duration_min": 120,
        },
    ],
}


def test_schemas_are_valid_and_accept_the_sample_spec():
    Draft202012Validator.check_schema(PLAN_SPEC_SCHEMA)
    for t in TOOL_DEFINITIONS:
        Draft202012Validator.check_schema(t["input_schema"])
        assert t["name"] and t["description"]
    Draft202012Validator(PLAN_SPEC_SCHEMA).validate(SPEC)


def test_plan_itinerary_output_is_json_and_consistent():
    out = tools.plan_itinerary(SPEC)
    json.dumps(out)
    assert out["plan_id"].startswith("plan-") and out["summary"]["n_stops"] == len(
        [s for s in out["stops"] if s["kind"] == "poi"]
    )
    times = [s["start" if s["kind"] == "poi" else "arrive"] for s in out["stops"]]
    assert times == sorted(times)
    assert out["summary"]["back_at_hotel"] <= "19:00"
    assert tools.plan_itinerary(SPEC)["route"] == out["route"]  # deterministic


def test_explain_and_weather_risk():
    out = tools.plan_itinerary(SPEC)
    ex = tools.explain_plan(out["plan_id"])
    json.dumps(ex)
    assert {s["node"] for s in ex["stops"] if s["kind"] == "poi"} == set(out["route"]) - {
        "__break__"
    }
    risk = tools.get_weather_risk(SPEC)
    park = next(p for p in risk["pois"] if p["node"] == "park")
    museum = next(p for p in risk["pois"] if p["node"] == "museum")
    assert all(s["risk_adjusted_compat"] == 1.0 for s in museum["slots"])
    assert park["best_start"] is not None


def test_replan_no_change_then_alert():
    out = tools.plan_itinerary(SPEC)
    first = next(s for s in out["stops"] if s["kind"] == "poi")
    calm = tools.replan_itinerary(out["plan_id"], first["node"], first["end"])
    assert calm["replanned"] is False and "plan" in calm
    # a storm alert that covers the rest of the day removes outdoor stops
    r = tools.replan_itinerary(
        out["plan_id"],
        first["node"],
        first["end"],
        new_alerts=[{"start": first["end"], "end": "19:00", "label": "storm"}],
    )
    assert json.dumps(r)
    kept = {s["node"] for s in r["plan"]["stops"] if s["kind"] == "poi"}
    assert first["node"] not in kept
    assert all(not next(p for p in SPEC["pois"] if p["id"] == k).get("outdoor") for k in kept)
    if r["replanned"]:
        assert r["reasons"] and "changes" in r


def test_replan_with_closure_and_slowdown():
    out = tools.plan_itinerary(SPEC)
    pois = [s["node"] for s in out["stops"] if s["kind"] == "poi"]
    r = tools.replan_itinerary(
        out["plan_id"], "HOTEL", "09:30", closed_poi_ids=[pois[0]], travel_slowdown=1.6, force=True
    )
    assert r["replanned"] and pois[0] not in r["plan"]["route"]


def test_errors_are_helpful():
    with pytest.raises(tools.ToolError, match="hotel"):
        tools.plan_itinerary({"pois": []})
    with pytest.raises(tools.ToolError, match="pois"):
        tools.plan_itinerary({"hotel": {"lat": 0, "lon": 0}, "pois": []})
    bad = json.loads(json.dumps(SPEC))
    bad["pois"][0]["open"] = "25:99"
    with pytest.raises(tools.ToolError, match="HH:MM"):
        tools.plan_itinerary(bad)
    bad = json.loads(json.dumps(SPEC))
    bad["weather"] = "tornado"
    with pytest.raises(tools.ToolError, match="weather"):
        tools.plan_itinerary(bad)
    with pytest.raises(tools.ToolError, match="unknown plan_id"):
        tools.explain_plan("nope")
    with pytest.raises(tools.ToolError, match="unknown tool"):
        tools.call_tool("nope", {})
    assert "error" in tools.safe_call_tool("explain_plan", {"plan_id": "nope"})
    assert "error" in tools.safe_call_tool("plan_itinerary", {"bogus": 1})


def test_travel_matrix_is_respected():
    spec = json.loads(json.dumps(SPEC))
    ids = ["HOTEL"] + [p["id"] for p in spec["pois"]]
    n = len(ids)
    spec["travel_matrix"] = {
        "ids": ids,
        "minutes": [[0 if i == j else 15 for j in range(n)] for i in range(n)],
    }
    out = tools.plan_itinerary(spec)
    stops = out["summary"]["n_stops"] + (1 if out["summary"]["uses_hotel_break"] else 0)
    assert out["summary"]["travel_min"] == pytest.approx(15 * (stops + 1), abs=0.1)
