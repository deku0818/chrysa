from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from chrysa.llm.base import ModelRequest
from chrysa.types.events import RuntimeEvent
from chrysa.types.messages import AssistantMessage, ToolCall, ToolResultMessage


@runtime_checkable
class RunObserver(Protocol):
    async def on_event(self, session_id: str, event: RuntimeEvent) -> None: ...
    async def on_model_start(self, session_id: str, request: ModelRequest) -> None: ...
    async def on_model_end(
        self, session_id: str, message: AssistantMessage
    ) -> None: ...
    async def on_tool_start(self, session_id: str, call: ToolCall) -> None: ...
    async def on_tool_end(
        self, session_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None: ...
    async def on_error(self, session_id: str, error: Exception) -> None: ...


class BaseRunObserver:
    """Standard no-op base class for read-only lifecycle observers."""

    async def on_event(self, session_id: str, event: RuntimeEvent) -> None: ...
    async def on_model_start(self, session_id: str, request: ModelRequest) -> None: ...
    async def on_model_end(
        self, session_id: str, message: AssistantMessage
    ) -> None: ...
    async def on_tool_start(self, session_id: str, call: ToolCall) -> None: ...
    async def on_tool_end(
        self, session_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None: ...
    async def on_error(self, session_id: str, error: Exception) -> None: ...


class NullObserver(BaseRunObserver):
    pass


@dataclass(frozen=True)
class CompositeObserver(BaseRunObserver):
    observers: Sequence[RunObserver] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "observers", tuple(self.observers))

    async def on_event(self, session_id: str, event: RuntimeEvent) -> None:
        await self._notify(lambda obs: obs.on_event(session_id, event))

    async def on_model_start(self, session_id: str, request: ModelRequest) -> None:
        await self._notify(lambda obs: obs.on_model_start(session_id, request))

    async def on_model_end(self, session_id: str, message: AssistantMessage) -> None:
        await self._notify(lambda obs: obs.on_model_end(session_id, message))

    async def on_tool_start(self, session_id: str, call: ToolCall) -> None:
        await self._notify(lambda obs: obs.on_tool_start(session_id, call))

    async def on_tool_end(
        self, session_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None:
        await self._notify(lambda obs: obs.on_tool_end(session_id, call, result))

    async def on_error(self, session_id: str, error: Exception) -> None:
        await self._notify(lambda obs: obs.on_error(session_id, error))

    async def _notify(self, call: Callable[[RunObserver], Awaitable[None]]) -> None:
        for observer in self.observers:
            try:
                await call(observer)
            except Exception:
                continue


class LoggingObserver(BaseRunObserver):
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("chrysa.runner")

    async def on_model_end(self, session_id: str, message: AssistantMessage) -> None:
        self._logger.info(
            "[%s] model end finish=%s tools=%d usage=%s",
            session_id,
            message.finish_reason,
            len(message.tool_calls),
            message.usage,
        )

    async def on_tool_end(
        self, session_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None:
        self._logger.info(
            "[%s] tool=%s id=%s is_error=%s",
            session_id,
            call.name,
            call.id,
            result.is_error,
        )

    async def on_error(self, session_id: str, error: Exception) -> None:
        self._logger.error("[%s] error: %s", session_id, error)
