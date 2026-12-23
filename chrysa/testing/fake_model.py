from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chrysa.llm.base import (
    BaseModelClient,
    ModelCompletedEvent,
    ModelRequest,
    ModelStreamEvent,
    make_model_options,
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
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        cache_control: Mapping[str, Any] | None = None,
        builtin_tools: Sequence[Mapping[str, Any]] = (),
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        provider_options: Mapping[str, Any] | None = None,
    ) -> None:
        if context_window is not None and context_window <= 0:
            raise ValueError("context_window must be > 0")
        self._turns = list(turns)
        self._cursor = [0]
        self._origin = origin
        self._context_window = context_window
        self._options = make_model_options(
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            cache_control=cache_control,
            builtin_tools=builtin_tools,
            extra_body=extra_body,
            extra_headers=extra_headers,
            provider_options=provider_options,
        )
        self.requests: list[ModelRequest] = []

    @property
    def origin(self) -> tuple[str, ...]:
        return self._origin

    @property
    def context_window(self) -> int | None:
        return self._context_window

    def add_turn(
        self, turn: ScriptedTurn | Callable[[ModelRequest], ScriptedTurn]
    ) -> None:
        self._turns.append(turn)

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        resolved = self.resolve_request(request)
        self.requests.append(resolved)
        idx = self._cursor[0]
        if idx >= len(self._turns):
            raise RuntimeError(f"FakeModelClient exhausted after {idx} turn(s)")
        entry = self._turns[idx]
        self._cursor[0] = idx + 1
        turn = entry(resolved) if callable(entry) else entry

        for ev in turn.extra_events:
            yield ev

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

        blocks: list[ContentBlock] = []
        if turn.thinking or turn.thinking_signature:
            blocks.append(
                ThinkingBlock(text=turn.thinking, signature=turn.thinking_signature)
            )
        if turn.text:
            blocks.append(TextBlock(turn.text))

        finish = turn.finish_reason or ("tool_calls" if turn.tool_calls else "stop")
        yield ModelCompletedEvent(
            message=AssistantMessage(
                content=tuple(blocks),
                tool_calls=turn.tool_calls,
                usage=turn.usage,
                finish_reason=finish,
                origin=self.origin,
            )
        )


def _split_chunks(text: str, size: int) -> list[str]:
    if size <= 0 or len(text) <= size:
        return [text]
    return [text[i : i + size] for i in range(0, len(text), size)]
