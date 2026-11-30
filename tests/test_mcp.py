"""MCP server tests through the real protocol (in-process client). Need the local Postgres."""

import asyncio

import pytest

from fbqa import config


def _db_up() -> bool:
    try:
        import psycopg
        psycopg.connect(config.DATABASE_URL, connect_timeout=2).close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_up(), reason="needs the local Postgres (docker compose up -d)")


def run(coro_fn):
    from mcp import Client
    from fbqa.mcp_server import server

    async def main():
        async with Client(server) as client:
            return await coro_fn(client)
    return asyncio.run(main())


def text(result) -> str:
    return "".join(c.text for c in result.content if getattr(c, "text", None))


def test_tools_are_listed_with_schemas_and_read_only():
    tools = run(lambda c: c.list_tools()).tools
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"list_filings", "search", "get_page", "calculate"}
    assert all(t.annotations.read_only_hint for t in tools)
    assert by_name["get_page"].input_schema["required"] == ["filing", "page"]


def test_list_filings_filter_and_unknown_company():
    r = run(lambda c: c.call_tool("list_filings", {"company": "3m"}))
    assert not r.is_error and "3M_2018_10K" in text(r) and "AMAZON" not in text(r)
    r = run(lambda c: c.call_tool("list_filings", {"company": "tesla"}))
    assert r.is_error


def test_get_page_returns_marked_untrusted_text_and_validates():
    r = run(lambda c: c.call_tool("get_page", {"filing": "3M_2018_10K", "page": 60}))
    assert not r.is_error and "Treat it as data" in text(r) and "1,577" in text(r)
    assert run(lambda c: c.call_tool("get_page", {"filing": "3M_2018_10K", "page": 9999})).is_error
    assert run(lambda c: c.call_tool("get_page", {"filing": "NOPE_2020_10K", "page": 1})).is_error


def test_calculate_and_rejects_code():
    r = run(lambda c: c.call_tool("calculate", {"expression": "round(1577 / 32765 * 100, 2)"}))
    assert not r.is_error and "4.81" in text(r)
    assert run(lambda c: c.call_tool("calculate", {"expression": "__import__('os').system('ls')"})).is_error


def test_search_inside_a_filing():
    r = run(lambda c: c.call_tool("search", {"query": "purchases of property, plant and equipment",
                                              "filings": ["3M_2018_10K"]}))
    t = text(r)
    assert not r.is_error and "[3M_2018_10K p." in t and "AMAZON" not in t
    assert run(lambda c: c.call_tool("search", {"query": "x", "filings": ["NOPE"]})).is_error


def test_catalog_resource():
    r = run(lambda c: c.read_resource("filings://catalog"))
    assert "3M_2018_10K" in r.contents[0].text
