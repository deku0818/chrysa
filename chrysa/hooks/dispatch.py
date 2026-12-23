from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable

import httpx

from chrysa.hooks.schema import (
    TOOL_FILTERED_EVENTS,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookEvent,
    HookResult,
)
from chrysa.types.messages import Message, text_content
from chrysa.types.xml import REMINDER_TAG

HOOK_PROTOCOL_VERSION = 1

HookFn: TypeAlias = Callable[[HookContext], Awaitable[HookResult] | HookResult]
HookFnT = TypeVar("HookFnT", bound=HookFn)


@runtime_checkable
class HookExecutor(Protocol):
    async def execute(self, ctx: HookContext) -> HookResult: ...


def _serialize_tail(
    messages: tuple[Message, ...], limit: int = 10
) -> list[dict[str, Any]]:
    tail = messages[-limit:] if limit > 0 else ()
    return [{"role": m.role, "id": m.id, "text": text_content(m)} for m in tail]


def _build_wire_input(ctx: HookContext, *, tail_limit: int = 10) -> dict[str, Any]:
    return {
        "version": HOOK_PROTOCOL_VERSION,
        "event": ctx.event,
        "session_id": ctx.session_id,
        "workspace": ctx.workspace,
        "payload": ctx.payload,
        "messages_tail": _serialize_tail(ctx.messages, limit=tail_limit),
    }


def parse_wire_output(raw: dict[str, Any]) -> HookResult:
    if raw.get("decision") in ("deny", "block"):
        return HookBlock(reason=str(raw.get("stopReason") or raw.get("reason") or ""))
    additional = raw.get("additionalContext")
    if isinstance(additional, str) and additional:
        tag = (
            raw["tag"]
            if "tag" in raw and (raw["tag"] is None or isinstance(raw["tag"], str))
            else REMINDER_TAG
        )
        raw_key = raw.get("key")
        key = raw_key if isinstance(raw_key, str) and raw_key else None
        return HookAdditionalContext(text=additional, tag=tag, key=key)
    return None


class CallableHook:
    def __init__(self, fn: HookFn) -> None:
        self._fn = fn

    async def execute(self, ctx: HookContext) -> HookResult:
        res = self._fn(ctx)
        if isinstance(res, Awaitable):
            return await res
        return res


class ShellHook:
    def __init__(
        self,
        command: str | list[str],
        *,
        timeout: float = 15.0,
        cwd: str | None = None,
    ) -> None:
        self.command = command
        self.timeout = timeout
        self.cwd = cwd

    async def _spawn(self) -> asyncio.subprocess.Process:
        pipes: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if self.cwd is not None:
            pipes["cwd"] = self.cwd
        if isinstance(self.command, str):
            return await asyncio.create_subprocess_shell(self.command, **pipes)
        return await asyncio.create_subprocess_exec(*self.command, **pipes)

    async def execute(self, ctx: HookContext) -> HookResult:
        payload_bytes = json.dumps(_build_wire_input(ctx), ensure_ascii=False).encode(
            "utf-8"
        )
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
            data = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return parse_wire_output(data) if isinstance(data, dict) else None


class HttpHook:
    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.timeout = timeout

    async def execute(self, ctx: HookContext) -> HookResult:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                self.url, json=_build_wire_input(ctx), headers=self.headers
            )
            resp.raise_for_status()
            data = resp.json()
            return parse_wire_output(data) if isinstance(data, dict) else None


@dataclass(frozen=True)
class _RegisteredHook:
    executor: HookExecutor
    pattern: re.Pattern[str] | None = None


def _matches(entry: _RegisteredHook, ctx: HookContext) -> bool:
    if entry.pattern is None or ctx.event not in TOOL_FILTERED_EVENTS:
        return True
    names = [ctx.payload.get("tool_name", "")]
    names.extend(tc["name"] for tc in ctx.payload.get("tool_calls", ()))
    return any(entry.pattern.search(name) for name in names)


class HookRegistry:
    def __init__(self) -> None:
        self._hooks: dict[HookEvent, list[_RegisteredHook]] = {}

    def register(
        self,
        event: HookEvent | Sequence[HookEvent],
        executor: HookExecutor | HookFn,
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
        reg = _RegisteredHook(executor=wrapped, pattern=pattern)
        for ev in events:
            self._hooks.setdefault(ev, []).append(reg)

    def on(
        self,
        *events: HookEvent,
        matcher: str | None = None,
    ) -> Callable[[HookFnT], HookFnT]:
        if not events:
            raise ValueError("At least one HookEvent is required")

        def decorator(fn: HookFnT) -> HookFnT:
            self.register(events, fn, matcher=matcher)
            return fn

        return decorator

    def _matching(self, ctx: HookContext) -> list[HookExecutor]:
        return [e.executor for e in self._hooks.get(ctx.event, ()) if _matches(e, ctx)]

    async def dispatch_collect(self, ctx: HookContext) -> list[HookResult]:
        results: list[HookResult] = []
        for executor in self._matching(ctx):
            res = await executor.execute(ctx)
            if res is not None:
                results.append(res)
                if isinstance(res, HookBlock):
                    break
        return results

    async def dispatch_first(self, ctx: HookContext) -> HookResult:
        for executor in self._matching(ctx):
            res = await executor.execute(ctx)
            if res is not None:
                return res
        return None
