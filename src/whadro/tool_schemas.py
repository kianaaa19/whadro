"""JSON Schemas for the LLM-facing tools (function calling and MCP share the same contract).

``TOOL_DEFINITIONS`` is in the Anthropic tool-use format (name, description, input_schema); the
same dictionaries work with OpenAI-style function calling after renaming ``input_schema`` to
``parameters``.
"""

from __future__ import annotations

import copy

_TIME = {"type": "string", "pattern": "^([01]?[0-9]|2[0-3]):[0-5][0-9]$", "description": "HH:MM"}
_UNIT = {"type": "number", "minimum": 0, "maximum": 1}

POI_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "Unique id; auto-assigned if missing."},
        "name": {"type": "string"},
        "lat": {"type": "number"},
        "lon": {"type": "number"},
        "category": {"type": "string"},
        "quality": {**_UNIT, "description": "Normalised quality/popularity, default 0.5."},
        "user_match": {**_UNIT, "description": "Match with the traveler's interests, default 0.5."},
        "category_fit": {**_UNIT, "description": "Category relevance, default 0.5."},
        "open": {**_TIME, "description": "Opening time HH:MM, default 09:00."},
        "close": {**_TIME, "description": "Closing time HH:MM, default 18:00."},
        "duration_min": {
            "type": "integer",
            "minimum": 5,
            "description": "Visit length, default 60.",
        },
        "outdoor": {"type": "boolean", "description": "Outdoor POIs are blocked by safety alerts."},
        "sensitivity": {
            "type": "object",
            "description": (
                "How much each weather factor spoils a visit (0 = not at all, 1 = ruins it)."
            ),
            "properties": {k: _UNIT for k in ("rain", "wind", "heat", "uv")},
            "additionalProperties": False,
        },
        "mandatory": {"type": "boolean", "description": "Must-visit if at all feasible."},
    },
    "required": ["name", "lat", "lon"],
}

WEATHER_SCHEMA = {
    "description": (
        "Either a preset name (clear, light_rain, heavy_rain, hot, mixed) or an ensemble forecast "
        "with 24 hourly intensities in [0, 1] per factor (rain: 0 dry .. 1 heavy; wind, heat, uv "
        "likewise) for each scenario."
    ),
    "oneOf": [
        {"type": "string", "enum": ["clear", "light_rain", "heavy_rain", "hot", "mixed"]},
        {
            "type": "object",
            "properties": {
                "scenarios": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "probability": {"type": "number", "minimum": 0},
                            "label": {"type": "string"},
                            "hourly": {
                                "type": "object",
                                "properties": {
                                    k: {
                                        "type": "array",
                                        "items": _UNIT,
                                        "minItems": 24,
                                        "maxItems": 24,
                                    }
                                    for k in ("rain", "wind", "heat", "uv")
                                },
                                "additionalProperties": False,
                            },
                        },
                        "required": ["hourly"],
                    },
                }
            },
            "required": ["scenarios"],
        },
    ],
}

ALERT_SCHEMA = {
    "type": "object",
    "properties": {
        "start": _TIME,
        "end": _TIME,
        "issued": {**_TIME, "description": "When the alert became known; default start of day."},
        "label": {"type": "string"},
    },
    "required": ["start", "end"],
}

PLAN_SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "hotel": {
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "name": {"type": "string"},
            },
            "required": ["lat", "lon"],
        },
        "pois": {"type": "array", "minItems": 1, "maxItems": 300, "items": POI_SCHEMA},
        "day_start": {**_TIME, "description": "Default 09:00."},
        "day_end": {**_TIME, "description": "Latest return to the hotel, default 19:00."},
        "mode": {"type": "string", "enum": ["walk", "bike", "car", "transit"], "default": "walk"},
        "weather": WEATHER_SCHEMA,
        "alerts": {"type": "array", "items": ALERT_SCHEMA},
        "risk_aversion": {**_UNIT, "description": "0 = expected value only, 1 = worst-case tail."},
        "allow_hotel_break": {"type": "boolean", "default": True},
        "break_min": {"type": "integer", "minimum": 10, "default": 60},
        "fatigue_limit_min": {
            "type": "integer",
            "minimum": 60,
            "description": "Longest stretch of active time without returning to the hotel.",
        },
        "travel_matrix": {
            "type": "object",
            "description": "Optional real travel times (e.g. from OSRM). ids must include HOTEL.",
            "properties": {
                "ids": {"type": "array", "items": {"type": "string"}},
                "minutes": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
                "km": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            },
            "required": ["ids", "minutes"],
        },
        "iterations": {"type": "integer", "minimum": 50, "maximum": 20000, "default": 1200},
        "seed": {"type": "integer", "default": 0},
    },
    "required": ["hotel", "pois"],
}


def _spec_tool(name: str, description: str) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {"spec": copy.deepcopy(PLAN_SPEC_SCHEMA)},
            "required": ["spec"],
        },
    }


TOOL_DEFINITIONS: list[dict] = [
    _spec_tool(
        "plan_itinerary",
        "Compute a weather-aware, hotel-anchored one-day itinerary with a deterministic solver. "
        "Returns ordered stops with arrival/start/end times, weather compatibility, whether a "
        "hotel break is used, POIs that are impossible today, and a plan_id for replanning. "
        "Never reorder or retime the stops yourself; call replan_itinerary instead.",
    ),
    {
        "name": "replan_itinerary",
        "description": (
            "Recompute the rest of the day after something changed (weather update, new safety "
            "alert, closure, delay). Starts from the traveler's current position and time, keeps "
            "visited POIs out, and penalises needless changes. Returns whether a replan was "
            "needed, the reasons, the new remaining plan and the list of changes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plan_id": {"type": "string"},
                "current_node": {
                    "type": "string",
                    "description": "HOTEL or the id of the POI the traveler just finished.",
                },
                "current_time": _TIME,
                "visited": {"type": "array", "items": {"type": "string"}},
                "observed_weather": {
                    "type": "object",
                    "description": "Observed hourly intensities so far, same layout as a scenario.",
                    "properties": {
                        "hourly": WEATHER_SCHEMA["oneOf"][1]["properties"]["scenarios"]["items"][
                            "properties"
                        ]["hourly"]
                    },
                },
                "new_alerts": {"type": "array", "items": ALERT_SCHEMA},
                "closed_poi_ids": {"type": "array", "items": {"type": "string"}},
                "travel_slowdown": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 4,
                    "description": "Observed travel time / planned travel time (1.5 = 50% slower).",
                },
                "stability_weight": {"type": "number", "minimum": 0, "default": 0.3},
                "force": {"type": "boolean", "description": "Replan even if no trigger fires."},
            },
            "required": ["plan_id", "current_node", "current_time"],
        },
    },
    _spec_tool(
        "get_weather_risk",
        "Risk-adjusted weather compatibility (0-1) of each POI for every feasible start hour, "
        "plus the best hour. Use it to answer 'when is the best time to visit X'.",
    ),
    {
        "name": "explain_plan",
        "description": (
            "Structured reasons for every stop in the current plan and for every POI that was left "
            "out. Narrate these facts; do not invent others."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"plan_id": {"type": "string"}},
            "required": ["plan_id"],
        },
    },
]

TOOL_BY_NAME = {t["name"]: t for t in TOOL_DEFINITIONS}
