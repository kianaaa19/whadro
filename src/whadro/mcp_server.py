"""MCP server exposing the WHADRO tools over stdio.

Run with ``whadro-mcp`` or ``python -m whadro.mcp_server`` (needs ``pip install whadro[mcp]``).
Works with both the 1.x (FastMCP) and 2.x (MCPServer) Python SDKs.

NOTE: no ``from __future__ import annotations`` here on purpose; the SDK builds the tool input
schema from the real annotation objects.
"""

from typing import Annotated, Any

from pydantic import Field

from . import tools
from .tool_schemas import PLAN_SPEC_SCHEMA, TOOL_BY_NAME

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "WHADRO plans one-day tourist itineraries anchored at a hotel, taking weather forecasts, "
    "opening hours, travel times and fatigue into account. Call plan_itinerary first, then "
    "replan_itinerary when conditions change during the trip. The solver is deterministic: "
    "never reorder or retime stops yourself, and explain results with explain_plan."
)

Spec = Annotated[dict[str, Any], Field(json_schema_extra=PLAN_SPEC_SCHEMA)]


def build_server():
    server = _Server("whadro", instructions=INSTRUCTIONS)

    @server.tool(name="plan_itinerary", description=TOOL_BY_NAME["plan_itinerary"]["description"])
    def plan_itinerary(spec: Spec) -> dict[str, Any]:
        return tools.plan_itinerary(spec)

    @server.tool(
        name="get_weather_risk", description=TOOL_BY_NAME["get_weather_risk"]["description"]
    )
    def get_weather_risk(spec: Spec) -> dict[str, Any]:
        return tools.get_weather_risk(spec)

    @server.tool(
        name="replan_itinerary", description=TOOL_BY_NAME["replan_itinerary"]["description"]
    )
    def replan_itinerary(
        plan_id: str,
        current_node: str,
        current_time: str,
        visited: list[str] | None = None,
        observed_weather: dict[str, Any] | None = None,
        new_alerts: list[dict[str, Any]] | None = None,
        closed_poi_ids: list[str] | None = None,
        travel_slowdown: float | None = None,
        stability_weight: float = 0.3,
        force: bool = False,
    ) -> dict[str, Any]:
        return tools.replan_itinerary(
            plan_id=plan_id,
            current_node=current_node,
            current_time=current_time,
            visited=visited,
            observed_weather=observed_weather,
            new_alerts=new_alerts,
            closed_poi_ids=closed_poi_ids,
            travel_slowdown=travel_slowdown,
            stability_weight=stability_weight,
            force=force,
        )

    @server.tool(name="explain_plan", description=TOOL_BY_NAME["explain_plan"]["description"])
    def explain_plan(plan_id: str) -> dict[str, Any]:
        return tools.explain_plan(plan_id)

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
