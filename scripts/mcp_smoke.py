"""End-to-end check over stdio: start the server as a subprocess (as Claude Code does) and call it.

    uv run python scripts/mcp_smoke.py
"""

import asyncio
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    params = StdioServerParameters(command="uv", args=["run", "--directory", str(ROOT), "python", "-m", "fbqa.mcp_server"])
    t0 = time.perf_counter()
    async with Client(params) as client:
        tools = await client.list_tools()
        print(f"connected in {time.perf_counter() - t0:.1f}s; tools: {[t.name for t in tools.tools]}")
        steps = [("list_filings", {"company": "3M"}),
                 ("search", {"query": "purchases of property, plant and equipment", "filings": ["3M_2018_10K"]}),
                 ("get_page", {"filing": "3M_2018_10K", "page": 60}),
                 ("calculate", {"expression": "1577 / 1000"}),
                 ("get_page", {"filing": "3M_2018_10K", "page": 0})]
        for name, args in steps:
            t = time.perf_counter()
            r = await client.call_tool(name, args)
            body = "".join(c.text for c in r.content if getattr(c, "text", None))
            print(f"- {name}({args}) -> error={r.is_error} {time.perf_counter() - t:.2f}s | {body[:110]!r}")


if __name__ == "__main__":
    asyncio.run(main())
    sys.exit(0)
