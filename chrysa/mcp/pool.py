from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, TextIO

import anyio
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED

from chrysa.mcp.client import MCPSession, mcp_tool_to_chrysa_tool
from chrysa.mcp.config import MCPServerConfig
from chrysa.tools.base import Tool, ToolContext, ToolResult


def _is_connection_lost(exc: Exception) -> bool:
    if isinstance(exc, McpError):
        return exc.error.code == CONNECTION_CLOSED
    return isinstance(
        exc,
        (
            EOFError,
            BrokenPipeError,
            ConnectionError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            anyio.EndOfStream,
        ),
    )


class MCPPool:
    """Built-in ToolProvider managing one or more official MCP servers.

    Persistent servers keep a long-lived MCPSession and reconnect once
    automatically if the peer closes the connection. Non-persistent servers
    open a fresh session per operation.
    """

    def __init__(
        self,
        servers: Sequence[MCPServerConfig] = (),
        *,
        tool_arg_mappings: Mapping[str, set[str]] | None = None,
        errlog: TextIO | None = None,
    ) -> None:
        self._configs: dict[str, MCPServerConfig] = {}
        self._sessions: dict[str, MCPSession] = {}
        self._tool_arg_mappings = dict(tool_arg_mappings or {})
        self._errlog = errlog
        for cfg in servers:
            self.add_server(cfg)

    def add_server(self, config: MCPServerConfig) -> None:
        if config.enabled:
            self._configs[config.name] = config

    @asynccontextmanager
    async def _session(self, config: MCPServerConfig) -> AsyncIterator[MCPSession]:
        if config.persistent:
            session = self._sessions.get(config.name)
            if session is None:
                session = self._sessions[config.name] = MCPSession(
                    config, errlog=self._errlog
                )
            yield session
            return
        session = MCPSession(config, errlog=self._errlog)
        try:
            yield session
        finally:
            await session.aclose()

    def _inject_tool_args(
        self,
        server_name: str,
        tool_name: str,
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> dict[str, Any]:
        namespaced = f"mcp__{server_name}__{tool_name}"
        injected = {
            param: ctx.tool_args[param]
            for param, tools in self._tool_arg_mappings.items()
            if (tool_name in tools or namespaced in tools) and param in ctx.tool_args
        }
        return {**args, **injected}

    async def _invoke(
        self,
        config: MCPServerConfig,
        tool_name: str,
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult:
        effective_args = self._inject_tool_args(config.name, tool_name, args, ctx)
        async with self._session(config) as session:
            try:
                return await session.call_tool(tool_name, effective_args)
            except Exception as exc:
                if not config.persistent or not _is_connection_lost(exc):
                    raise
                await session.aclose()
                return await session.call_tool(tool_name, effective_args)

    async def load_server(self, config: MCPServerConfig) -> list[Tool]:
        async with self._session(config) as session:
            raw_tools = await session.list_raw_tools()

        async def invoke(
            name: str, args: dict[str, Any], ctx: ToolContext
        ) -> ToolResult:
            return await self._invoke(config, name, args, ctx)

        return [mcp_tool_to_chrysa_tool(raw, invoke) for raw in raw_tools]

    async def get_tools(self, names: Sequence[str] | None = None) -> list[Tool]:
        results = await asyncio.gather(
            *(self.load_server(cfg) for cfg in self._configs.values()),
            return_exceptions=True,
        )
        allowed = set(names) if names is not None else None
        return [
            t
            for res in results
            if not isinstance(res, BaseException)
            for t in res
            if allowed is None or t.name in allowed
        ]

    async def probe(self, config: MCPServerConfig) -> list[str]:
        session = MCPSession(config, errlog=self._errlog)
        try:
            return [str(t.name) for t in await session.list_raw_tools()]
        finally:
            await session.aclose()

    async def aclose(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            await session.aclose()
