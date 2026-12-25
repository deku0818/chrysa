from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable

import httpx

from chrysa.hooks.schema import (
    TOOL_FILTERED_EVENTS,
    HookAddition,
    HookContext,
    HookDeny,
    HookEvent,
    HookResult,
)
from chrysa.types.messages import text_content
from chrysa.types.xml import REMINDER_TAG

HOOK_PROTOCOL_VERSION = 1

HookHandler: TypeAlias = Callable[[HookContext], Awaitable[HookResult] | HookResult]
HookHandlerT = TypeVar("HookHandlerT", bound=HookHandler)


@runtime_checkable
class HookExecutor(Protocol):
    async def execute(self, context: HookContext, /) -> HookResult: ...


class HookRegistry:
    def __init__(self) -> None:
        self._hooks: dict[HookEvent, list[_RegisteredHook]] = {}

    def register(
        self,
        event: HookEvent | Sequence[HookEvent],
        executor: HookExecutor | HookHandler,
        *,
        matcher: str | None = None,
    ) -> None:
        events: tuple[HookEvent, ...] = (
            (event,) if isinstance(event, str) else tuple(event)
        )
        if not events:
            raise ValueError("At least one HookEvent is required")
        wrapped = (
            executor if isinstance(executor, HookExecutor) else CallableHook(executor)
        )
        pattern = re.compile(matcher) if matcher else None
        entry = _RegisteredHook(executor=wrapped, pattern=pattern)
        for ev in events:
            self._hooks.setdefault(ev, []).append(entry)

    def on(
        self,
        *events: HookEvent,
        matcher: str | None = None,
    ) -> Callable[[HookHandlerT], HookHandlerT]:
        if not events:
            raise ValueError("At least one HookEvent is required")

        def decorator(handler: HookHandlerT) -> HookHandlerT:
            self.register(events, handler, matcher=matcher)
            return handler

        return decorator

    async def dispatch_collect(self, context: HookContext) -> list[HookResult]:
        results: list[HookResult] = []
        for executor in self._matching(context):
            res = await executor.execute(context)
            if res is not None:
                results.append(res)
                if isinstance(res, HookDeny):
                    break
        return results

    async def dispatch_first(self, context: HookContext) -> HookResult:
        for executor in self._matching(context):
            res = await executor.execute(context)
            if res is not None:
                return res
        return None

    def _matching(self, ctx: HookContext) -> list[HookExecutor]:
        return [e.executor for e in self._hooks.get(ctx.event, ()) if _matches(e, ctx)]


class CallableHook:
    def __init__(self, handler: HookHandler) -> None:
        self._handler = handler

    async def execute(self, context: HookContext) -> HookResult:
        res = self._handler(context)
        return await res if isinstance(res, Awaitable) else res


class BaseWireHook(ABC):
    """Abstract base class for out-of-process JSON wire-protocol hooks."""

    def build_input(self, context: HookContext) -> dict[str, Any]:
        return build_wire_input(context)

    def parse_output(self, raw: dict[str, Any]) -> HookResult:
        return parse_wire_output(raw)

    @abstractmethod
    async def send(self, payload: dict[str, Any]) -> Any: ...

    async def execute(self, context: HookContext) -> HookResult:
        data = await self.send(self.build_input(context))
        return self.parse_output(data) if isinstance(data, dict) else None


@dataclass(frozen=True)
class ShellHook(BaseWireHook):
    command: str | Sequence[str]
    timeout: float = field(default=15.0, kw_only=True)
    cwd: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("Hook timeout must be > 0")
        if not isinstance(self.command, str):
            object.__setattr__(self, "command", tuple(self.command))

    async def send(self, payload: dict[str, Any]) -> Any:
        payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        proc = await self._spawn()
        try:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(payload_bytes), timeout=self.timeout
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return None
        if proc.returncode != 0 or not stdout.strip():
            return None
        try:
            return json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    async def _spawn(self) -> asyncio.subprocess.Process:
        pipes = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": self.cwd,
        }
        if isinstance(self.command, str):
            return await asyncio.create_subprocess_shell(self.command, **pipes)
        return await asyncio.create_subprocess_exec(*self.command, **pipes)


@dataclass(frozen=True)
class HttpHook(BaseWireHook):
    url: str
    headers: Mapping[str, str] | None = field(default=None, kw_only=True)
    timeout: float = field(default=15.0, kw_only=True)

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("Hook timeout must be > 0")
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers or {})))

    async def send(self, payload: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                self.url,
                json=payload,
                headers=dict(self.headers),  # type: ignore[arg-type]
            )
            resp.raise_for_status()
            return resp.json()


def build_wire_input(context: HookContext) -> dict[str, Any]:
    return {
        "version": HOOK_PROTOCOL_VERSION,
        "event": context.event,
        "session_id": context.session_id,
        "workspace": context.workspace,
        "payload": context.payload,
        "messages_tail": [
            {"role": m.role, "id": m.id, "text": text_content(m)}
            for m in context.messages[-10:]
        ],
    }


def parse_wire_output(raw: dict[str, Any]) -> HookResult:
    if raw.get("decision") in ("deny", "block"):
        return HookDeny(reason=str(raw.get("stopReason") or raw.get("reason") or ""))
    if isinstance(text := raw.get("additionalContext"), str) and text:
        raw_tag = raw.get("tag", REMINDER_TAG)
        tag = raw_tag if raw_tag is None or isinstance(raw_tag, str) else REMINDER_TAG
        key = k if isinstance(k := raw.get("key"), str) and k else None
        return HookAddition(text=text, tag=tag, key=key)
    return None


@dataclass(frozen=True)
class _RegisteredHook:
    executor: HookExecutor
    pattern: re.Pattern[str] | None = None


def _matches(entry: _RegisteredHook, ctx: HookContext) -> bool:
    if entry.pattern is None or ctx.event not in TOOL_FILTERED_EVENTS:
        return True
    names = (
        ctx.payload.get("tool_name", ""),
        *(tc["name"] for tc in ctx.payload.get("tool_calls", ())),
    )
    return any(entry.pattern.search(name) for name in names)
