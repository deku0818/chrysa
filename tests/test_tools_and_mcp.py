from __future__ import annotations

import asyncio
import contextvars
import threading
import time
import types
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData
from pydantic import BaseModel, Field

from chrysa import (
    HttpServer,
    ImageBlock,
    MCPPool,
    StdioServer,
    TextBlock,
    ToolContext,
    ToolRegistry,
    ToolResult,
    tool,
)
from chrysa.mcp import convert_mcp_result
from chrysa.tools import truncate_tool_batch, truncate_tool_result


async def test_tool_decorator_with_future_annotations_and_context() -> None:
    @tool
    async def greet(name: str, ctx: ToolContext, excited: bool = False) -> str:
        """
        Greet a user by name.
        """
        suffix = "!" if excited else "."
        return f"Hello {name} ({ctx.session_id}){suffix}"

    assert greet.name == "greet"
    assert greet.description == "Greet a user by name."
    assert "ctx" not in greet.parameters.get("properties", {})
    assert "name" in greet.parameters["properties"]

    res = await greet.execute(
        {"name": "Ada", "excited": True},
        ToolContext(session_id="t-1", tool_call_id="c-1"),
    )
    assert res.is_error is False
    assert res.content == (TextBlock("Hello Ada (t-1)!"),)

    bad = await greet.execute({"excited": True})
    assert bad.is_error is True
    assert "Invalid arguments" in bad.content[0].text  # type: ignore[union-attr]


async def test_tool_registry_sources_dedup_and_filtering() -> None:
    @tool
    def t1() -> str:
        return "static"

    @tool
    def t2() -> str:
        return "from-mod"

    mod = types.ModuleType("sample_mod")
    mod.t2 = t2  # type: ignore[attr-defined]
    mod._hidden = t1  # type: ignore[attr-defined]

    async def dynamic_provider(names):
        @tool(name="t1")
        def dup() -> str:
            return "shadowed"

        @tool
        def t3() -> str:
            return "dyn"

        return [dup, t3]

    reg = ToolRegistry()
    reg.register_tool(t1)
    reg.register_provider("mod", mod)
    reg.register_provider("dyn", dynamic_provider)

    all_tools = await reg.get_tools()
    assert [t.name for t in all_tools] == ["t1", "t2", "t3"]
    # Static t1 wins deduplication over duplicate from dynamic provider.
    assert (await all_tools[0].execute({})).content == (TextBlock("static"),)

    filtered = await reg.get_tools(enabled=["t2", "t3"], disabled=["t3"])
    assert [t.name for t in filtered] == ["t2"]

    view = reg.filter(enabled=["t1", "t2"]).filter(disabled=["t1"])
    assert [t.name for t in await view.get_tools()] == ["t2"]
    assert [t.name for t in await reg.get_tools()] == ["t1", "t2", "t3"]

    assert reg.unregister_tool("t1") is True
    assert reg.unregister_tool("t1") is False
    after_unreg = await reg.get_tools()
    assert [t.name for t in after_unreg] == ["t2", "t1", "t3"]
    assert (await after_unreg[1].execute({})).content == (TextBlock("shadowed"),)


async def test_truncation_with_overflow_sink_and_batch_budget() -> None:
    saved: list[tuple[str, str, str, int]] = []

    class MemorySink:
        async def save(
            self,
            *,
            tool_name: str,
            tool_call_id: str,
            content: str,
            max_bytes: int,
        ) -> str:
            saved.append((tool_name, tool_call_id, content, max_bytes))
            return f"Preview: {content[:20]}... saved to /tmp/overflow.txt"

    big = ToolResult.text("x" * 200)
    out = await truncate_tool_result(
        big, max_bytes=120, sink=MemorySink(), tool_name="bash", tool_call_id="c9"
    )
    assert out.meta["truncated"] is True
    assert saved == [("bash", "c9", "x" * 200, 120)]
    assert "/tmp/overflow.txt" in out.content[0].text  # type: ignore[union-attr]

    # Default truncation reports bytes and remaining lines.
    multiline = ToolResult.text("\n".join(f"line-{i}" for i in range(60)))
    plain = await truncate_tool_result(multiline, max_bytes=160)
    assert plain.meta["truncated"] is True
    assert "lines), limit 160 bytes" in plain.content[0].text  # type: ignore[union-attr]

    # Multimodal results (e.g. image) are skipped rather than text-truncated.
    img_res = ToolResult(
        content=(
            TextBlock("y" * 500),
            ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
        )
    )
    img_out = await truncate_tool_result(img_res, max_bytes=100)
    assert img_out is img_res

    # Round fair-share budget splits round_max_bytes across oversized siblings.
    batch = [
        ("t1", "c1", ToolResult.text("a" * 3000)),
        ("t2", "c2", ToolResult.text("b" * 3000)),
        ("t3", "c3", ToolResult.text("tiny")),
    ]
    shrunk = await truncate_tool_batch(
        batch, tool_max_bytes=5000, round_max_bytes=2000, min_bytes=512
    )
    assert shrunk[0].meta.get("truncated") is True
    assert shrunk[1].meta.get("truncated") is True
    assert shrunk[2].meta.get("truncated") is None
    assert len(shrunk[0].content[0].text.encode("utf-8")) <= 1000  # type: ignore[union-attr]
    assert len(shrunk[1].content[0].text.encode("utf-8")) <= 1000  # type: ignore[union-attr]


async def test_mcp_conversion_and_pool_reconnect() -> None:
    raw_res = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="hello"),
            SimpleNamespace(type="image", data="AQID", mimeType="image/png"),
            SimpleNamespace(
                type="resource",
                resource=SimpleNamespace(text="res-body", uri="file:///a"),
            ),
        ],
        structuredContent=None,
        isError=False,
    )
    converted = convert_mcp_result(raw_res)
    assert converted.is_error is False
    assert converted.content == (
        TextBlock("hello"),
        ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
        TextBlock("res-body"),
    )

    class _FlakySession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.closed = 0

        async def list_raw_tools(self):
            return [
                SimpleNamespace(
                    name="search",
                    description="search docs",
                    inputSchema={
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                )
            ]

        async def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
            self.calls.append((name, args))
            if len(self.calls) == 1:
                raise McpError(ErrorData(code=CONNECTION_CLOSED, message="closed"))
            return ToolResult.text(f"found:{args['q']}:{args['tenant']}")

        async def aclose(self) -> None:
            self.closed += 1

    cfg = StdioServer(name="srv", command="fake-cmd")
    pool = MCPPool([cfg], tool_arg_mappings={"tenant": {"search"}})
    fake_session = _FlakySession()
    pool._sessions["srv"] = fake_session  # type: ignore[assignment]

    tools = await pool.get_tools()
    assert [t.name for t in tools] == ["search"]

    res = await tools[0].execute(
        {"q": "chrysa"}, ToolContext(tool_args={"tenant": "acme"})
    )
    assert res.content == (TextBlock("found:chrysa:acme"),)
    assert fake_session.closed == 1
    assert len(fake_session.calls) == 2

    with pytest.raises(ValueError):
        StdioServer(name="bad", command="cmd", timeout=0)
    with pytest.raises(ValueError):
        HttpServer(name="bad", url="https://mcp.test", timeout=-5.0)


async def test_tool_args_schema_instantiates_nested_pydantic_models() -> None:
    class _Item(BaseModel):
        label: str
        count: int = 1

    class _BatchInput(BaseModel):
        items: list[_Item]

    @tool(args_schema=_BatchInput)
    async def batch(items: list[_Item]) -> str:
        assert all(isinstance(it, _Item) for it in items)
        return ",".join(f"{it.label}:{it.count}" for it in items)

    res = await batch.execute({"items": [{"label": "a"}, {"label": "b", "count": 3}]})
    assert not res.is_error
    assert res.content == (TextBlock("a:1,b:3"),)


def test_tool_preserves_annotated_field_descriptions() -> None:
    @tool
    async def read_doc(
        file_path: Annotated[str, Field(description="Path to file")],
        pages: Annotated[str | None, Field(description="Page range like 1-3")] = None,
    ) -> str:
        return f"{file_path}:{pages}"

    props = read_doc.parameters["properties"]
    assert props["file_path"]["description"] == "Path to file"
    assert props["pages"]["description"] == "Page range like 1-3"


async def test_sync_tool_runs_in_thread_preserves_contextvars_and_respects_timeout() -> (
    None
):
    req_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "req_var", default="none"
    )
    main_tid = threading.get_ident()
    seen_tids: list[int] = []

    @tool
    def blocking_work(delay: float) -> str:
        seen_tids.append(threading.get_ident())
        time.sleep(delay)
        return f"ctx={req_var.get()}"

    token = req_var.set("trace-42")
    try:
        t0 = time.monotonic()
        r1, r2 = await asyncio.gather(
            blocking_work.execute({"delay": 0.06}),
            blocking_work.execute({"delay": 0.06}),
        )
        elapsed = time.monotonic() - t0
    finally:
        req_var.reset(token)

    assert not r1.is_error and not r2.is_error
    assert r1.content == (TextBlock("ctx=trace-42"),)
    assert all(tid != main_tid for tid in seen_tids)
    assert elapsed < 0.11

    with pytest.raises(ValueError):

        @tool(timeout=0)
        def bad_zero() -> str:
            return "no"

    with pytest.raises(ValueError):

        @tool(timeout=-1.5)
        async def bad_neg() -> str:
            return "no"

    @tool(timeout=0.05)
    async def slow_async() -> str:
        await asyncio.sleep(1.0)
        return "done"

    timed_out = await slow_async.execute({})
    assert timed_out.is_error is True
    assert timed_out.content == (TextBlock("Tool 'slow_async' timed out after 0.05s"),)

    @tool(timeout=5.0)
    async def inner_timeout_tool() -> str:
        raise TimeoutError("upstream socket read timed out")

    inner_err = await inner_timeout_tool.execute({})
    assert inner_err.is_error is True
    assert "timed out after 5s" not in inner_err.content[0].text  # type: ignore[union-attr]
    assert "Tool 'inner_timeout_tool' failed: upstream socket read timed out" in (
        inner_err.content[0].text  # type: ignore[union-attr]
    )
