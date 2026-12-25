from __future__ import annotations

import asyncio
import contextvars
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData
from pydantic import BaseModel, Field

from chrysa import (
    DEFAULT_TOOL_OFFLOADER,
    AgentRunner,
    BaseToolOffloader,
    FileOffloadWriter,
    HttpServer,
    ImageBlock,
    MCPPool,
    OffloadContext,
    StdioServer,
    TextBlock,
    ToolCall,
    ToolContext,
    ToolOffloader,
    ToolRegistry,
    ToolResult,
    ToolResultMessage,
    text_content,
    tool,
)
from chrysa.mcp import convert_mcp_result
from chrysa.testing import FakeModelClient, ScriptedTurn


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
    reg.register(t1)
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

    assert reg.unregister("t1") is True
    assert reg.unregister("t1") is False
    after_unreg = await reg.get_tools()
    assert [t.name for t in after_unreg] == ["t2", "t1", "t3"]
    assert (await after_unreg[1].execute({})).content == (TextBlock("shadowed"),)

    reg_multi = ToolRegistry()
    reg_multi.register(t1, t2)
    assert [t.name for t in await reg_multi.get_tools()] == ["t1", "t2"]


async def test_tool_offloader_writers_fallback_and_batch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    for bad_kwargs in (
        {"max_bytes": 0},
        {"max_bytes": -10},
        {"round_max_bytes": 0},
        {"preview_bytes": 0},
    ):
        with pytest.raises(ValueError):
            ToolOffloader(**bad_kwargs)  # type: ignore[arg-type]

    default_offloader = ToolOffloader(max_bytes=120, preview_bytes=60)
    ctx_ws = OffloadContext(
        tool_name="bash",
        tool_call_id="call/9",
        session_id="sess-1",
        workspace="/y-codespaces/chrysa",
    )
    payload = "\n".join(f"日志行-{i}-你好世界" for i in range(30))
    out = await default_offloader.offload(ToolResult.text(payload), context=ctx_ws)
    assert out.meta["offloaded"] is True
    expected_file = (
        tmp_path / "-y-codespaces-chrysa" / "offload" / "sess-1" / "bash_call_9.txt"
    )
    assert out.meta["offloaded_path"] == str(expected_file)
    assert expected_file.read_text(encoding="utf-8") == payload
    out_text = out.content[0].text  # type: ignore[union-attr]
    assert str(expected_file) in out_text
    assert "日志行-0-你好世界" in out_text
    assert "日志行-29-你好世界" in out_text

    trailing_blank_out = await default_offloader.offload(
        ToolResult.text("\n\n" + "H" * 80 + "\n" + "T" * 80 + "\n\n"),
        context=OffloadContext(
            tool_name="bash", tool_call_id="c_blank", session_id="s1"
        ),
    )
    trailing_text = trailing_blank_out.content[0].text  # type: ignore[union-attr]
    assert "HHHH" in trailing_text and "TTTT" in trailing_text

    mapped_root = tmp_path / "host_mount"
    mapped = ToolOffloader(
        max_bytes=100,
        preview_bytes=40,
        writer=FileOffloadWriter(mapped_root, visible_dir="/sandbox/offload"),
    )
    mapped_out = await mapped.offload(
        ToolResult.text("Z" * 300),
        context=OffloadContext(tool_name="rg", tool_call_id="c2", session_id="s2"),
    )
    assert mapped_out.meta["offloaded_path"] == "/sandbox/offload/s2/rg_c2.txt"
    assert (mapped_root / "s2" / "rg_c2.txt").read_text(encoding="utf-8") == "Z" * 300

    remote_calls: list[tuple[str, str, str, str]] = []

    async def remote_writer(content: str, ctx: OffloadContext) -> str:
        remote_calls.append(
            (ctx.session_id, ctx.workspace, ctx.tool_arguments["user_id"], content)
        )
        return f"/tmp/remote/{ctx.tool_name}-{ctx.tool_call_id}.txt"

    remote = ToolOffloader(max_bytes=80, preview_bytes=30, writer=remote_writer)
    remote_out = await remote.offload(
        ToolResult.text("R" * 200),
        context=OffloadContext(
            tool_name="bash",
            tool_call_id="r1",
            session_id="s-rem",
            workspace="/workspace",
            tool_arguments={"user_id": "u_42"},
        ),
    )
    assert remote_calls == [("s-rem", "/workspace", "u_42", "R" * 200)]
    assert remote_out.meta["offloaded_path"] == "/tmp/remote/bash-r1.txt"

    async def broken_writer(content: str, ctx: OffloadContext) -> str:
        raise OSError("disk full")

    fallback = ToolOffloader(max_bytes=160, writer=broken_writer)
    multiline = ToolResult.text("\n".join(f"line-{i}" for i in range(60)))
    plain = await fallback.offload(multiline)
    assert plain.meta.get("offloaded") is None
    assert plain.meta["truncated"] is True
    plain_text = plain.content[0].text  # type: ignore[union-attr]
    assert "lines), limit 160 bytes]" in plain_text
    assert len(plain_text.encode("utf-8")) <= 160

    img_res = ToolResult(
        content=(
            TextBlock("y" * 500),
            ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
        )
    )
    assert await default_offloader.offload(img_res) is img_res

    batch_offloader = ToolOffloader(
        max_bytes=5000,
        round_max_bytes=2000,
        preview_bytes=200,
        writer=tmp_path / "batch_offload",
        min_result_bytes=512,
    )
    batch = [
        (OffloadContext("t1", "c1", session_id="sb"), ToolResult.text("a" * 3000)),
        (OffloadContext("t2", "c2", session_id="sb"), ToolResult.text("b" * 3000)),
        (OffloadContext("t3", "c3", session_id="sb"), ToolResult.text("tiny")),
    ]
    shrunk = await batch_offloader.offload_batch(batch)
    assert shrunk[0].meta.get("offloaded") is True
    assert shrunk[1].meta.get("offloaded") is True
    assert shrunk[2].meta.get("offloaded") is None


async def test_base_tool_offloader_and_template_subclasses(tmp_path: Path) -> None:
    class _JsonExtWriter(FileOffloadWriter):
        def resolve_target(self, context: OffloadContext) -> tuple[Path, str]:
            host_path, _ = super().resolve_target(context)
            json_path = host_path.with_suffix(".json")
            return json_path, str(json_path)

    with pytest.raises(AttributeError):
        DEFAULT_TOOL_OFFLOADER.max_bytes = 10  # type: ignore[misc]

    class _PerToolOffloader(ToolOffloader):
        def resolve_limit(
            self,
            result: ToolResult,
            *,
            context: OffloadContext,
            max_bytes: int | None = None,
        ) -> int | None:
            if context.tool_name == "keep_raw":
                return None
            base = super().resolve_limit(result, context=context, max_bytes=max_bytes)
            return (
                min(base, 50)
                if base is not None and context.tool_name == "tight_cap"
                else base
            )

        def format_offloaded(
            self,
            full_text: str,
            *,
            total_bytes: int,
            limit_bytes: int,
            preview_bytes: int,
            path: str,
            context: OffloadContext,
        ) -> str:
            return f"[{context.tool_name} -> {path} ({total_bytes}B/{limit_bytes}B)]"

    per_tool = _PerToolOffloader(
        max_bytes=500, preview_bytes=40, writer=_JsonExtWriter(tmp_path)
    )
    batch_res = await per_tool.offload_batch(
        [
            (
                OffloadContext("keep_raw", "c1", session_id="s1"),
                ToolResult.text("K" * 800),
            ),
            (
                OffloadContext("tight_cap", "c2", session_id="s1"),
                ToolResult.text("T" * 80),
            ),
        ]
    )
    assert batch_res[0].meta.get("offloaded") is None
    assert batch_res[1].meta.get("offloaded") is True
    assert str(batch_res[1].meta["offloaded_path"]).endswith(".json")
    assert batch_res[1].content[0].text.endswith("(80B/50B)]")  # type: ignore[union-attr]

    async def _fail(content: str, ctx: OffloadContext) -> str:
        raise OSError("ro")

    trunc_res = await _PerToolOffloader(max_bytes=500, writer=_fail).offload(
        ToolResult.text("T" * 180), context=OffloadContext("tight_cap", "c3")
    )
    assert "limit 50 bytes]" in trunc_res.content[0].text  # type: ignore[union-attr]

    class _MemoryStoreOffloader(BaseToolOffloader):
        def __init__(self) -> None:
            self.blobs: dict[str, str] = {}

        async def offload(
            self,
            result: ToolResult,
            *,
            context: OffloadContext | None = None,
            max_bytes: int | None = None,
        ) -> ToolResult:
            raw = "".join(b.text for b in result.content if isinstance(b, TextBlock))
            if len(raw) <= 20:
                return result
            key = f"mem://{context.tool_call_id if context else 'x'}"
            self.blobs[key] = raw
            return ToolResult.text(f"stored:{key}", meta={"offloaded": True})

    @tool
    def dump() -> str:
        return "X" * 100

    custom_off = _MemoryStoreOffloader()
    runner = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(tool_calls=(ToolCall(id="m1", name="dump"),)),
                ScriptedTurn(text="done"),
            ]
        ),
        tools=[dump],
        offloader=custom_off,
    )
    await runner.run_to_completion("s-mem-off", "dump it")
    assert custom_off.blobs == {"mem://m1": "X" * 100}
    msgs = [s.message for s in await runner.store.get_messages("s-mem-off")]
    tool_msg = next(m for m in msgs if isinstance(m, ToolResultMessage))
    assert text_content(tool_msg) == "stored:mem://m1"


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
    pool = MCPPool([cfg], tool_argument_mappings={"tenant": {"search"}})
    fake_session = _FlakySession()
    pool._sessions["srv"] = fake_session  # type: ignore[assignment]

    tools = await pool.get_tools()
    assert [t.name for t in tools] == ["search"]
    assert [t.name for t in await pool.load(cfg)] == ["search"]

    res = await tools[0].execute(
        {"q": "chrysa"}, ToolContext(tool_arguments={"tenant": "acme"})
    )
    assert res.content == (TextBlock("found:chrysa:acme"),)
    assert fake_session.closed == 1
    assert len(fake_session.calls) == 2

    with pytest.raises(ValueError):
        StdioServer(name="bad", command="cmd", timeout=0)
    with pytest.raises(ValueError):
        HttpServer(name="bad", url="https://mcp.test", timeout=-5.0)


async def test_tool_schema_instantiates_nested_pydantic_models() -> None:
    class _Item(BaseModel):
        label: str
        count: int = 1

    class _BatchInput(BaseModel):
        items: list[_Item]

    @tool(schema=_BatchInput)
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
