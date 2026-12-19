from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from chrysa.llm.base import ModelRequest
from chrysa.types.events import RuntimeEvent
from chrysa.types.messages import AssistantMessage, ToolCall, ToolResultMessage


@runtime_checkable
class RunObserver(Protocol):
    async def on_event(self, thread_id: str, event: RuntimeEvent) -> None: ...

    async def on_model_start(self, thread_id: str, request: ModelRequest) -> None: ...

    async def on_model_end(self, thread_id: str, message: AssistantMessage) -> None: ...

    async def on_tool_start(self, thread_id: str, call: ToolCall) -> None: ...

    async def on_tool_end(
        self, thread_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None: ...

    async def on_error(self, thread_id: str, error: Exception) -> None: ...


class NullObserver:
    async def on_event(self, thread_id: str, event: RuntimeEvent) -> None:
        return None

    async def on_model_start(self, thread_id: str, request: ModelRequest) -> None:
        return None

    async def on_model_end(self, thread_id: str, message: AssistantMessage) -> None:
        return None

    async def on_tool_start(self, thread_id: str, call: ToolCall) -> None:
        return None

    async def on_tool_end(
        self, thread_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None:
        return None

    async def on_error(self, thread_id: str, error: Exception) -> None:
        return None


class CompositeObserver:
    def __init__(self, observers: Sequence[RunObserver] = ()) -> None:
        self._observers = list(observers)

    async def _fanout(self, method: str, *args: Any) -> None:
        for obs in self._observers:
            try:
                await getattr(obs, method)(*args)
            except Exception:
                continue

    async def on_event(self, thread_id: str, event: RuntimeEvent) -> None:
        await self._fanout("on_event", thread_id, event)

    async def on_model_start(self, thread_id: str, request: ModelRequest) -> None:
        await self._fanout("on_model_start", thread_id, request)

    async def on_model_end(self, thread_id: str, message: AssistantMessage) -> None:
        await self._fanout("on_model_end", thread_id, message)

    async def on_tool_start(self, thread_id: str, call: ToolCall) -> None:
        await self._fanout("on_tool_start", thread_id, call)

    async def on_tool_end(
        self, thread_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None:
        await self._fanout("on_tool_end", thread_id, call, result)

    async def on_error(self, thread_id: str, error: Exception) -> None:
        await self._fanout("on_error", thread_id, error)


class LoggingObserver(NullObserver):
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("chrysa.runner")

    async def on_model_end(self, thread_id: str, message: AssistantMessage) -> None:
        self._logger.info(
            "[%s] model end finish=%s tools=%d usage=%s",
            thread_id,
            message.finish_reason,
            len(message.tool_calls),
            message.usage,
        )

    async def on_tool_end(
        self, thread_id: str, call: ToolCall, result: ToolResultMessage
    ) -> None:
        self._logger.info(
            "[%s] tool=%s id=%s is_error=%s",
            thread_id,
            call.name,
            call.id,
            result.is_error,
        )

    async def on_error(self, thread_id: str, error: Exception) -> None:
        self._logger.error("[%s] error: %s", thread_id, error)
