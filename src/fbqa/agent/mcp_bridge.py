"""Use the agent with tools served over MCP, instead of calling Python functions directly.

The agent loop is synchronous; the MCP client is async. MCPToolBridge runs one MCP client session
on a background event loop and gives the loop two plain functions:
- specs(): the server's tools, converted from MCP schemas to OpenAI function-tool definitions
  (discovered at runtime: the agent has no hard-coded knowledge of these tools);
- call(name, args): call a tool over MCP and return its text (errors as "Error: ...").

Citation checking needs to know which pages the agent saw. The server does not report that, so
the bridge reads the "[FILING p.N]" labels in tool results, as any client could.
"""

import asyncio
import re
import threading
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[3]
PAGE_LABEL = re.compile(r"\[([A-Za-z0-9_.\-]+) p\.(\d+)\]")


def default_server() -> StdioServerParameters:
    return StdioServerParameters(command="uv", args=["run", "--directory", str(ROOT), "python", "-m", "fbqa.mcp_server"])


class MCPToolBridge:
    def __init__(self, params: StdioServerParameters | None = None):
        self._params = params or default_server()
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._client: Client | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._main = asyncio.run_coroutine_threadsafe(self._session(), self._loop)
        self._ready.wait(timeout=120)
        if self._error:
            raise self._error
        self._tools = self._run(self._client.list_tools()).tools

    async def _session(self):
        self._stop = asyncio.Event()
        try:
            async with Client(self._params) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:  # surface connection errors to the caller
            self._error = e
            self._ready.set()

    def _run(self, coro, timeout: float = 120):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def specs(self) -> list[dict]:
        """MCP tool schemas -> OpenAI Responses function tools. strict=False: MCP schemas have
        optional parameters, which OpenAI's strict mode does not allow."""
        return [{"type": "function", "name": t.name, "description": t.description or "",
                 "parameters": t.input_schema, "strict": False} for t in self._tools]

    def call(self, name: str, args: dict) -> str:
        r = self._run(self._client.call_tool(name, args))
        body = "".join(c.text for c in r.content if getattr(c, "text", None))
        return f"Error: {body}" if r.is_error else body

    @staticmethod
    def pages_in(text: str) -> set[tuple[str, int]]:
        """(filing, 0-indexed page) for every [FILING p.N] label in a tool result."""
        return {(d, int(p) - 1) for d, p in PAGE_LABEL.findall(text)}

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._main.result(timeout=30)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
