from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Unpack

from chrysa.llm.base import (
    BaseModelClient,
    ModelCompletedEvent,
    ModelOptionKwargs,
    ModelRequest,
    ModelStreamEvent,
)
from chrysa.types.events import (
    TextDeltaEvent,
    ThinkingDeltaEvent,
    UsageEvent,
)
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    Usage,
)


@dataclass(frozen=True)
class ScriptedTurn:
    text: str = ""
    thinking: str = ""
    thinking_signature: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage | None = None
    finish_reason: str = ""
    chunk_size: int = 0
    error: Exception | None = None
    extra_events: tuple[ModelStreamEvent, ...] = ()


class FakeModelClient(BaseModelClient):
    """Deterministic scripted model client for unit and integration tests."""

    def __init__(
        self,
        turns: Sequence[ScriptedTurn | Callable[[ModelRequest], ScriptedTurn]] = (),
        *,
        origin: tuple[str, ...] = ("fake", "test-model"),
        context_window: int | None = None,
        **options: Unpack[ModelOptionKwargs],
    ) -> None:
        self._configure_base(context_window=context_window, **options)
        self._turns = list(turns)
        self._cursor = _TurnCursor()
        self._origin = origin
        self.requests: list[ModelRequest] = []

    @property
    def origin(self) -> tuple[str, ...]:
        return self._origin

    def add_turn(
        self, turn: ScriptedTurn | Callable[[ModelRequest], ScriptedTurn]
    ) -> None:
        self._turns.append(turn)

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        resolved = self.resolve_request(request)
        self.requests.append(resolved)
        idx = self._cursor.take(len(self._turns))
        entry = self._turns[idx]
        turn = entry(resolved) if callable(entry) else entry

        for event in turn.extra_events:
            yield event

        if turn.thinking:
            for piece in _split_chunks(turn.thinking, turn.chunk_size):
                yield ThinkingDeltaEvent(delta=piece)

        if turn.text:
            for piece in _split_chunks(turn.text, turn.chunk_size):
                yield TextDeltaEvent(delta=piece)

        if turn.error is not None:
            raise turn.error

        if turn.usage is not None:
            yield UsageEvent(usage=turn.usage)

        yield ModelCompletedEvent(message=self._build_message(turn))

    def _build_message(self, turn: ScriptedTurn) -> AssistantMessage:
        blocks: list[ContentBlock] = []
        if turn.thinking or turn.thinking_signature:
            blocks.append(
                ThinkingBlock(text=turn.thinking, signature=turn.thinking_signature)
            )
        if turn.text:
            blocks.append(TextBlock(turn.text))
        finish = turn.finish_reason or ("tool_calls" if turn.tool_calls else "stop")
        return AssistantMessage(
            content=tuple(blocks),
            tool_calls=turn.tool_calls,
            usage=turn.usage,
            finish_reason=finish,
            origin=self.origin,
        )


@dataclass
class _TurnCursor:
    index: int = 0

    def take(self, total: int) -> int:
        if self.index >= total:
            raise RuntimeError(f"FakeModelClient exhausted after {self.index} turn(s)")
        current = self.index
        self.index += 1
        return current


def _split_chunks(text: str, size: int) -> list[str]:
    if size <= 0 or len(text) <= size:
        return [text]
    return [text[i : i + size] for i in range(0, len(text), size)]
