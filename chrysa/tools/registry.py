from __future__ import annotations

import asyncio
import inspect
import types
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import TypeAlias

from chrysa.tools.base import Tool, ToolProvider

ProviderSource: TypeAlias = (
    ToolProvider
    | Callable[[Sequence[str] | None], Awaitable[Sequence[Tool]]]
    | types.ModuleType
)


def _intersect(
    base: frozenset[str] | None, incoming: Iterable[str] | None
) -> frozenset[str] | None:
    if incoming is None:
        return base
    items = frozenset(incoming)
    return items if base is None else (base & items)


class ToolRegistry:
    """Registry supporting static tools, Python modules, async callables, and ToolProviders."""

    def __init__(
        self,
        tools: Sequence[Tool] = (),
        *,
        enabled: Sequence[str] | None = None,
        disabled: Sequence[str] | None = None,
    ) -> None:
        self._static: dict[str, Tool] = {}
        self._providers: dict[str, ProviderSource] = {}
        self._enabled: frozenset[str] | None = (
            frozenset(enabled) if enabled is not None else None
        )
        self._disabled: frozenset[str] = (
            frozenset(disabled) if disabled is not None else frozenset()
        )
        if tools:
            self.register_tools(tools)

    def register_tool(self, tool: Tool) -> None:
        self._static[tool.name] = tool

    def register_tools(self, tools: Sequence[Tool]) -> None:
        for t in tools:
            self.register_tool(t)

    def unregister_tool(self, name: str) -> bool:
        return self._static.pop(name, None) is not None

    def register_provider(self, name: str, provider: ProviderSource) -> None:
        self._providers[name] = provider

    def unregister_provider(self, name: str) -> bool:
        return self._providers.pop(name, None) is not None

    def filter(
        self,
        *,
        enabled: Sequence[str] | None = None,
        disabled: Sequence[str] | None = None,
    ) -> ToolRegistry:
        """Derive a filtered registry view sharing registered tools and providers."""
        view = ToolRegistry()
        view._static = dict(self._static)
        view._providers = dict(self._providers)
        view._enabled = _intersect(self._enabled, enabled)
        view._disabled = self._disabled | frozenset(disabled or ())
        return view

    async def get_tools(
        self,
        names: Sequence[str] | None = None,
        *,
        enabled: Sequence[str] | None = None,
        disabled: Sequence[str] | None = None,
    ) -> list[Tool]:
        allowed = _intersect(_intersect(self._enabled, names), enabled)
        blocked = self._disabled | frozenset(disabled or ())
        query_names = tuple(allowed) if allowed is not None else None

        collected: list[Tool] = list(self._static.values())
        if self._providers:
            results = await asyncio.gather(
                *(_load_source(src, query_names) for src in self._providers.values()),
                return_exceptions=True,
            )
            for res in results:
                if isinstance(res, BaseException):
                    continue
                collected.extend(res)

        seen: set[str] = set()
        unique: list[Tool] = []
        for t in collected:
            if t.name in seen or t.name in blocked:
                continue
            if allowed is not None and t.name not in allowed:
                continue
            seen.add(t.name)
            unique.append(t)
        return unique


async def _load_source(
    source: ProviderSource, names: Sequence[str] | None
) -> Sequence[Tool]:
    if isinstance(source, ToolProvider):
        return await source.get_tools(names)
    if inspect.ismodule(source):
        return _collect_from_module(source)
    if callable(source):
        return await source(names)
    raise TypeError(f"Unsupported tool provider source: {type(source)!r}")


def _collect_from_module(module: types.ModuleType) -> list[Tool]:
    found: list[Tool] = []
    for attr in dir(module):
        if attr.startswith("_"):
            continue
        obj = getattr(module, attr)
        if isinstance(obj, Tool):
            found.append(obj)
    return found
