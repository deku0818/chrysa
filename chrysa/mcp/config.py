from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias


@dataclass(frozen=True)
class StdioServer:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | Path | None = None
    timeout: float = 30.0
    persistent: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("MCP server timeout must be > 0")


@dataclass(frozen=True)
class HttpServer:
    name: str
    url: str
    transport: Literal["sse", "streamable_http"] = "streamable_http"
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0
    persistent: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("MCP server timeout must be > 0")


MCPServerConfig: TypeAlias = StdioServer | HttpServer
