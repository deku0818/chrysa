from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Self, TypeAlias, TypeVar

from chrysa.types._sentinel import UNSET, Unset, resolve_unset
from chrysa.types.events import (
    SearchEndEvent,
    SearchStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallGeneratingEvent,
    UsageEvent,
)
from chrysa.types.messages import (
    AssistantMessage,
    Message,
    ServerToolResultBlock,
    ServerToolUseBlock,
    ThinkingBlock,
    ToolCall,
    ToolSpec,
)

T = TypeVar("T")


class ModelError(Exception):
    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class PromptTooLongError(ModelError):
    pass


class AuthenticationError(ModelError):
    pass


class TransientModelError(ModelError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.retry_after = retry_after


class RateLimitError(TransientModelError):
    pass


@dataclass(frozen=True)
class ModelRequest:
    messages: tuple[Message, ...]
    system_prompt: str | None = None
    tools: tuple[ToolSpec, ...] = ()
    builtin_tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | dict[str, Any] | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    cache_control: dict[str, Any] | None = None
    response_format: dict[str, Any] | type[Any] | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    provider_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelOptions:
    max_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    cache_control: dict[str, Any] | None = None
    builtin_tools: tuple[dict[str, Any], ...] = ()
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    provider_options: dict[str, Any] = field(default_factory=dict)

    def apply(self, request: ModelRequest) -> ModelRequest:
        if self == _DEFAULT_MODEL_OPTIONS:
            return request
        return replace(
            request,
            builtin_tools=request.builtin_tools or self.builtin_tools,
            max_tokens=_pick(request.max_tokens, self.max_tokens),
            temperature=_pick(request.temperature, self.temperature),
            reasoning_effort=_pick(request.reasoning_effort, self.reasoning_effort),
            cache_control=_pick(request.cache_control, self.cache_control),
            extra_body={**self.extra_body, **request.extra_body},
            extra_headers={**self.extra_headers, **request.extra_headers},
            provider_options={**self.provider_options, **request.provider_options},
        )


def _pick(value: T | None, default: T | None) -> T | None:
    return default if value is None else value


_DEFAULT_MODEL_OPTIONS = ModelOptions()


def make_model_options(
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    cache_control: Mapping[str, Any] | None = None,
    builtin_tools: Sequence[Mapping[str, Any]] = (),
    extra_body: Mapping[str, Any] | None = None,
    extra_headers: Mapping[str, str] | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> ModelOptions:
    return ModelOptions(
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        cache_control=dict(cache_control) if cache_control is not None else None,
        builtin_tools=tuple(dict(item) for item in builtin_tools),
        extra_body=dict(extra_body) if extra_body else {},
        extra_headers=dict(extra_headers) if extra_headers else {},
        provider_options=dict(provider_options) if provider_options else {},
    )


@dataclass(frozen=True)
class ModelCompletedEvent:
    message: AssistantMessage


ModelStreamEvent: TypeAlias = (
    TextDeltaEvent
    | ThinkingDeltaEvent
    | ToolCallGeneratingEvent
    | SearchStartEvent
    | SearchEndEvent
    | UsageEvent
    | ModelCompletedEvent
)


class BaseModelClient(ABC):
    """Standard abstract base class for LLM provider adapters.

    Subclasses implement ``stream()`` as the single primitive; ``complete()``
    aggregates ``stream()`` by default and may be overridden for non-streaming
    endpoints.
    """

    _context_window: int | None = None
    _options: ModelOptions = _DEFAULT_MODEL_OPTIONS

    @property
    @abstractmethod
    def origin(self) -> tuple[str, ...]:
        """Stable tuple identifying the provider/model source for reasoning replay isolation."""

    @property
    def context_window(self) -> int | None:
        return self._context_window

    @property
    def options(self) -> ModelOptions:
        return self._options

    def with_options(
        self,
        *,
        max_tokens: int | Unset | None = UNSET,
        temperature: float | Unset | None = UNSET,
        reasoning_effort: str | Unset | None = UNSET,
        cache_control: Mapping[str, Any] | Unset | None = UNSET,
        builtin_tools: Sequence[Mapping[str, Any]] | Unset = UNSET,
        extra_body: Mapping[str, Any] | Unset | None = UNSET,
        extra_headers: Mapping[str, str] | Unset | None = UNSET,
        provider_options: Mapping[str, Any] | Unset | None = UNSET,
    ) -> Self:
        base = self._options
        cloned = copy.copy(self)
        cloned._options = make_model_options(
            max_tokens=resolve_unset(max_tokens, base.max_tokens),
            temperature=resolve_unset(temperature, base.temperature),
            reasoning_effort=resolve_unset(reasoning_effort, base.reasoning_effort),
            cache_control=resolve_unset(cache_control, base.cache_control),
            builtin_tools=resolve_unset(builtin_tools, base.builtin_tools),
            extra_body=resolve_unset(extra_body, base.extra_body),
            extra_headers=resolve_unset(extra_headers, base.extra_headers),
            provider_options=resolve_unset(provider_options, base.provider_options),
        )
        return cloned

    def resolve_request(self, request: ModelRequest) -> ModelRequest:
        return self._options.apply(request)

    def prepare_messages(self, messages: Sequence[Message]) -> list[Message]:
        return strip_foreign_reasoning(messages, self.origin)

    @abstractmethod
    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]: ...

    async def complete(self, request: ModelRequest) -> AssistantMessage:
        completed: AssistantMessage | None = None
        async for event in self.stream(request):
            if isinstance(event, ModelCompletedEvent):
                completed = event.message
        if completed is None:
            raise ModelError("Model stream ended without a ModelCompletedEvent")
        return completed

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _configure_base(
        self,
        *,
        context_window: int | None = None,
        options: ModelOptions = _DEFAULT_MODEL_OPTIONS,
    ) -> None:
        if context_window is not None and context_window <= 0:
            raise ValueError("context_window must be > 0")
        self._context_window = context_window
        self._options = options


_FOREIGN_BLOCK_TYPES = (ThinkingBlock, ServerToolUseBlock, ServerToolResultBlock)


def strip_foreign_reasoning(
    messages: Sequence[Message], origin: tuple[str, ...]
) -> list[Message]:
    """Strip reasoning blocks, signatures, and provider-specific extras from
    AssistantMessages generated by a different model origin."""
    projected: list[Message] = []
    for msg in messages:
        if not isinstance(msg, AssistantMessage):
            projected.append(msg)
            continue
        if origin and msg.origin == origin:
            projected.append(msg)
            continue
        kept_blocks = tuple(
            b for b in msg.content if not isinstance(b, _FOREIGN_BLOCK_TYPES)
        )
        cleaned_calls = tuple(
            ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments)
            for tc in msg.tool_calls
        )
        if not kept_blocks and not cleaned_calls:
            continue
        projected.append(
            replace(
                msg,
                content=kept_blocks,
                tool_calls=cleaned_calls,
                origin=(),
                provider_extra={},
            )
        )
    return projected
