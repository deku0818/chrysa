from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from functools import cache
from typing import Any, Self, TextIO, TypeVar, assert_never

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from chrysa.mcp.config import HttpServer, MCPServerConfig, StdioServer
from chrysa.tools.base import Tool, ToolContext, ToolResult
from chrysa.types.messages import ContentBlock, ImageBlock, TextBlock

T = TypeVar("T")


class MCPSession:
    """Thin lifecycle wrapper around official mcp.ClientSession.

    Runs the transport's AsyncExitStack inside a single dedicated owner task so
    anyio cancel scopes are always entered and exited from the same task, even
    when connect() and aclose() are called from different tasks.
    """

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        errlog: TextIO | None = None,
    ) -> None:
        self.config = config
        self._errlog = errlog
        self._session: ClientSession | None = None
        self._owner_task: asyncio.Task[None] | None = None
        self._close_event: asyncio.Event | None = None
        self._lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._session is not None and (
            self._owner_task is not None and not self._owner_task.done()
        )

    async def connect(self) -> ClientSession:
        async with self._lock:
            if self.connected and self._session is not None:
                return self._session
            if self._owner_task is not None and self._owner_task.done():
                self._clear_state()

            ready: asyncio.Future[ClientSession] = (
                asyncio.get_running_loop().create_future()
            )
            close_event = asyncio.Event()
            owner = asyncio.create_task(self._run_lifecycle(ready, close_event))
            try:
                session = await ready
            except BaseException:
                close_event.set()
                await asyncio.gather(owner, return_exceptions=True)
                raise

            self._session = session
            self._owner_task = owner
            self._close_event = close_event
            return session

    async def list_raw_tools(self) -> list[Any]:
        session = await self.connect()
        return list((await self._wait(session.list_tools())).tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        session = await self.connect()
        return convert_mcp_result(await self._wait(session.call_tool(name, arguments)))

    async def aclose(self) -> None:
        async with self._lock:
            owner = self._owner_task
            close_event = self._close_event
            self._clear_state()
            if close_event is not None:
                close_event.set()
            if owner is not None:
                await asyncio.gather(owner, return_exceptions=True)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def _wait(self, coro: Awaitable[T]) -> T:
        return await asyncio.wait_for(coro, timeout=self.config.timeout)

    def _clear_state(self) -> None:
        self._session = None
        self._owner_task = None
        self._close_event = None

    async def _run_lifecycle(
        self,
        ready: asyncio.Future[ClientSession],
        close_event: asyncio.Event,
    ) -> None:
        async with AsyncExitStack() as stack:
            try:
                read_stream, write_stream = await self._wait(
                    self._open_transport(stack)
                )
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await self._wait(session.initialize())
            except BaseException as exc:
                if not ready.done():
                    ready.set_exception(exc)
                return
            if not ready.done():
                ready.set_result(session)
            await close_event.wait()

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        cfg = self.config
        match cfg:
            case StdioServer():
                params = StdioServerParameters(
                    command=cfg.command,
                    args=list(cfg.args),
                    env={**os.environ, **cfg.env} if cfg.env else None,
                    cwd=str(cfg.cwd) if cfg.cwd is not None else None,
                )
                return await stack.enter_async_context(
                    stdio_client(params, errlog=self._errlog or _devnull())
                )
            case HttpServer(transport="sse"):
                return await stack.enter_async_context(
                    sse_client(
                        cfg.url, headers=cfg.headers or None, timeout=cfg.timeout
                    )
                )
            case HttpServer(transport="streamable_http"):
                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        headers=cfg.headers or None,
                        timeout=httpx.Timeout(cfg.timeout),
                    )
                )
                read_stream, write_stream, _ = await stack.enter_async_context(
                    streamable_http_client(cfg.url, http_client=http_client)
                )
                return read_stream, write_stream
            case _:
                assert_never(cfg)


def convert_mcp_tool(
    mcp_tool: Any,
    invoker: Callable[[str, dict[str, Any], ToolContext], Awaitable[ToolResult]],
) -> Tool:
    name = str(mcp_tool.name)
    schema = getattr(mcp_tool, "inputSchema", None) or {
        "type": "object",
        "properties": {},
    }

    async def _handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return await invoker(name, args, ctx)

    return Tool(
        name=name,
        description=str(getattr(mcp_tool, "description", "") or ""),
        parameters=dict(schema),
        handler=_handler,
        validate_arguments=False,
    )


def convert_mcp_result(raw: Any) -> ToolResult:
    blocks = [
        block
        for item in (getattr(raw, "content", None) or ())
        if (block := _convert_mcp_item(item)) is not None
    ]
    structured = getattr(raw, "structuredContent", None)
    if not blocks and structured is not None:
        blocks.append(TextBlock(json.dumps(structured, ensure_ascii=False)))

    return ToolResult(
        content=tuple(blocks),
        is_error=bool(getattr(raw, "isError", False)),
    )


def _convert_mcp_item(item: Any) -> ContentBlock | None:
    match getattr(item, "type", ""):
        case "text":
            return TextBlock(text) if (text := getattr(item, "text", "")) else None
        case "image":
            return ImageBlock(
                source_type="base64",
                data=str(getattr(item, "data", "")),
                media_type=str(getattr(item, "mimeType", "image/png")),
            )
        case "resource":
            if (res := getattr(item, "resource", None)) is None:
                return None
            if (text := getattr(res, "text", None)) is not None:
                return TextBlock(str(text))
            uri = getattr(res, "uri", None)
            return TextBlock(f"[resource: {uri}]") if uri else None
        case _:
            return TextBlock(str(item))


@cache
def _devnull() -> TextIO:
    return open(os.devnull, "w")
