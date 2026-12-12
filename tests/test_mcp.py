"""End-to-end test: start the MCP server as a subprocess and talk to it like a real client."""

import asyncio
import json
import sys

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from .test_tools import SPEC  # noqa: E402


def _payload(result):
    """Extract the JSON payload from a tool result (structured content or text block)."""
    structured = getattr(result, "structuredContent", None) or getattr(
        result, "structured_content", None
    )
    if structured:
        return structured.get("result", structured)
    return json.loads(result.content[0].text)


async def _session_test():
    params = StdioServerParameters(command=sys.executable, args=["-m", "whadro.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listing = await session.list_tools()
            names = {t.name for t in listing.tools}
            plan_tool = next(t for t in listing.tools if t.name == "plan_itinerary")
            plan = _payload(await session.call_tool("plan_itinerary", {"spec": SPEC}))
            first = next(s for s in plan["stops"] if s["kind"] == "poi")
            replan = _payload(
                await session.call_tool(
                    "replan_itinerary",
                    {
                        "plan_id": plan["plan_id"],
                        "current_node": first["node"],
                        "current_time": first["end"],
                        "new_alerts": [{"start": first["end"], "end": "19:00"}],
                    },
                )
            )
            explain = _payload(
                await session.call_tool("explain_plan", {"plan_id": plan["plan_id"]})
            )
            bad = await session.call_tool("explain_plan", {"plan_id": "does-not-exist"})
            return names, plan_tool, plan, replan, explain, bad


def test_mcp_server_roundtrip():
    names, plan_tool, plan, replan, explain, bad = asyncio.run(
        asyncio.wait_for(_session_test(), timeout=120)
    )
    assert names == {"plan_itinerary", "get_weather_risk", "replan_itinerary", "explain_plan"}
    # the rich JSON schema reaches the client, not just "an object"
    schema = getattr(plan_tool, "inputSchema", None) or plan_tool.input_schema  # 1.x / 2.x
    spec_schema = schema["properties"]["spec"]
    assert "pois" in spec_schema.get("properties", {})
    assert plan["stops"] and plan["plan_id"].startswith("plan-")
    assert "plan" in replan and replan["plan"]["plan_id"] == plan["plan_id"]
    assert explain["stops"]
    assert getattr(bad, "isError", None) or getattr(bad, "is_error", None)  # 1.x / 2.x
