"""Minimal tool-use loop: an LLM calls the WHADRO solver as a tool.

Requires ``pip install -e ".[llm]"`` and ANTHROPIC_API_KEY. This script needs network access and
an API key, so it is NOT run in CI; the tool layer it uses (``whadro.tools``) is fully tested.

    python examples/llm_agent.py "One day, we love museums, rain is a worry"
"""

import json
import os
import sys
from pathlib import Path

import anthropic

from whadro.tool_schemas import TOOL_DEFINITIONS
from whadro.tools import safe_call_tool

MODEL = os.environ.get("WHADRO_MODEL", "claude-sonnet-5-5")
CATALOG = json.loads((Path(__file__).parent / "plan_spec.json").read_text())

SYSTEM = f"""You are a trip-planning assistant. You do NOT order or time stops yourself.
1. Turn the traveler's wishes into a spec for the plan_itinerary tool, using this candidate POI
   catalog and hotel (adjust user_match, mandatory, weather, risk_aversion etc. from the request):
{json.dumps(CATALOG)}
2. Call plan_itinerary, then explain_plan, and answer from those results only.
3. If the traveler reports a change (rain, delay, closure), call replan_itinerary with the plan_id.
Keep answers short and list the stops with times."""


def run(user_message: str, max_turns: int = 8) -> str:
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": user_message}]
    for _ in range(max_turns):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                out = safe_call_tool(block.name, block.input)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(out),
                        "is_error": "error" in out,
                    }
                )
        messages.append({"role": "user", "content": results})
    return "Stopped after too many tool calls."


if __name__ == "__main__":
    print(run(" ".join(sys.argv[1:]) or "Plan a relaxed day, we like museums and rain worries us."))
