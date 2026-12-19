from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from functools import cache
from typing import Any, TextIO, assert_never

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from chrysa.mcp.config import HttpServer, MCPServerConfig, StdioServer
from chrysa.tools.base import Tool, ToolContext, ToolResult
from chrysa.types.messages import ContentBlock, ImageBlock, TextBlock


@cache
def _devnull() -> TextIO:
    return open(os.devnull, "w")


def convert_mcp_result(raw: Any) -> ToolResult:
    blocks: list[ContentBlock] = []
    for item in getattr(raw, "content", None) or ():
        itype = getattr(item, "type", "")
        if itype == "text":
            text = getattr(item, "text", "")
            if text:
                blocks.append(TextBlock(text))
        elif itype == "image":
            blocks.append(
                ImageBlock(
                    source_type="base64",
                    data=str(getattr(item, "data", "")),
                    media_type=str(getattr(item, "mimeType", "image/png")),
                )
            )
        elif itype == "resource":
            res = getattr(item, "resource", None)
            if res is not None:
                text = getattr(res, "text", None)
                if text is not None:
                    blocks.append(TextBlock(str(text)))
                elif getattr(res, "uri", None):
                    blocks.append(TextBlock(f"[resource: {res.uri}]"))
        else:
            blocks.append(TextBlock(str(item)))

    structured = getattr(raw, "structuredContent", None)
    if not blocks and structured is not None:
        blocks.append(TextBlock(json.dumps(structured, ensure_ascii=False)))

    return ToolResult(
        content=tuple(blocks),
        is_error=bool(getattr(raw, "isError", False)),
    )


def mcp_tool_to_chrysa_tool(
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
        validate_args=False,
    )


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
                self._session = None
                self._owner_task = None
                self._close_event = None

            loop = asyncio.get_running_loop()
            ready: asyncio.Future[ClientSession] = loop.create_future()
            close_event = asyncio.Event()

            async def _lifecycle() -> None:
                async with AsyncExitStack() as stack:
                    try:
                        read_stream, write_stream = await asyncio.wait_for(
                            self._open_transport(stack), timeout=self.config.timeout
                        )
                        session = await stack.enter_async_context(
                            ClientSession(read_stream, write_stream)
                        )
                        await asyncio.wait_for(
                            session.initialize(), timeout=self.config.timeout
                        )
                    except BaseException as exc:
                        if not ready.done():
                            ready.set_exception(exc)
                        return
                    if not ready.done():
                        ready.set_result(session)
                    await close_event.wait()

            owner = asyncio.create_task(_lifecycle())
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
                read_s, write_s, _ = await stack.enter_async_context(
                    streamable_http_client(cfg.url, http_client=http_client)
                )
                return read_s, write_s
            case _:
                assert_never(cfg)

    async def list_raw_tools(self) -> list[Any]:
        session = await self.connect()
        resp = await asyncio.wait_for(session.list_tools(), timeout=self.config.timeout)
        return list(resp.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        session = await self.connect()
        raw = await asyncio.wait_for(
            session.call_tool(name, arguments), timeout=self.config.timeout
        )
        return convert_mcp_result(raw)

    async def aclose(self) -> None:
        async with self._lock:
            owner = self._owner_task
            close_event = self._close_event
            self._session = None
            self._owner_task = None
            self._close_event = None
            if close_event is not None:
                close_event.set()
            if owner is not None:
                await asyncio.gather(owner, return_exceptions=True)
