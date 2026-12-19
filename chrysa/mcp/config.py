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


@dataclass(frozen=True)
class HttpServer:
    name: str
    url: str
    transport: Literal["sse", "streamable_http"] = "streamable_http"
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0
    persistent: bool = False
    enabled: bool = True


MCPServerConfig: TypeAlias = StdioServer | HttpServer
