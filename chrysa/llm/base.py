from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Self, TypeAlias, TypedDict, TypeVar, Unpack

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

DEFAULT_CONTEXT_WINDOW = 200_000
DEFAULT_MAX_TOKENS = 8_192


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


class ModelOptionKwargs(TypedDict, total=False):
    max_tokens: int | None
    temperature: float | None
    reasoning_effort: str | None
    cache_control: Mapping[str, Any] | None
    builtin_tools: Sequence[Mapping[str, Any]]
    builtin_search: bool
    extra_body: Mapping[str, Any] | None
    extra_headers: Mapping[str, str] | None
    provider_options: Mapping[str, Any] | None


@dataclass(frozen=True)
class ModelRequest:
    messages: tuple[Message, ...]
    system_prompt: str | None = None
    tools: tuple[ToolSpec, ...] = ()
    builtin_tools: tuple[dict[str, Any], ...] = ()
    builtin_search: bool = False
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
    builtin_search: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    provider_options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, **kwargs: Unpack[ModelOptionKwargs]) -> ModelOptions:
        if not kwargs:
            return _DEFAULT_MODEL_OPTIONS
        normalized: dict[str, Any] = dict(kwargs)
        if (cache_control := normalized.get("cache_control")) is not None:
            normalized["cache_control"] = dict(cache_control)
        if "builtin_tools" in normalized:
            normalized["builtin_tools"] = tuple(
                dict(item) for item in normalized["builtin_tools"]
            )
        for key in ("extra_body", "extra_headers", "provider_options"):
            if key in normalized:
                normalized[key] = dict(normalized[key] or {})
        return cls(**normalized)

    def apply(self, request: ModelRequest) -> ModelRequest:
        if self == _DEFAULT_MODEL_OPTIONS:
            return request
        return replace(
            request,
            builtin_tools=request.builtin_tools or self.builtin_tools,
            builtin_search=request.builtin_search or self.builtin_search,
            max_tokens=_pick(request.max_tokens, self.max_tokens),
            temperature=_pick(request.temperature, self.temperature),
            reasoning_effort=_pick(request.reasoning_effort, self.reasoning_effort),
            cache_control=_pick(request.cache_control, self.cache_control),
            extra_body={**self.extra_body, **request.extra_body},
            extra_headers={**self.extra_headers, **request.extra_headers},
            provider_options={**self.provider_options, **request.provider_options},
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

    _context_window: int = DEFAULT_CONTEXT_WINDOW
    _max_input_tokens: int | None = None
    _options: ModelOptions = ModelOptions()

    @property
    @abstractmethod
    def origin(self) -> tuple[str, ...]:
        """Stable tuple identifying the provider/model source for reasoning replay isolation."""

    @property
    def context_window(self) -> int:
        return self._context_window

    @property
    def max_input_tokens(self) -> int | None:
        return self._max_input_tokens

    @property
    def options(self) -> ModelOptions:
        return self._options

    def with_options(self, **updates: Unpack[ModelOptionKwargs]) -> Self:
        cloned = copy.copy(self)
        if not updates:
            return cloned
        merged: dict[str, Any] = {
            f.name: getattr(self._options, f.name) for f in fields(self._options)
        }
        merged.update(updates)
        cloned._options = ModelOptions.from_kwargs(**merged)
        return cloned

    def resolve_request(self, request: ModelRequest) -> ModelRequest:
        return self._options.apply(request)

    def prepare_messages(self, messages: Sequence[Message]) -> list[Message]:
        return strip_foreign_reasoning(messages, self.origin)

    async def prepare(self, *, max_tokens: int | None = None) -> None:
        return None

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

    def _set_limits(
        self,
        context_window: int | None = None,
        max_input_tokens: int | None = None,
    ) -> None:
        if context_window is not None and context_window <= 0:
            raise ValueError("context_window must be > 0")
        if max_input_tokens is not None and max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be > 0")
        window = (
            context_window if context_window is not None else DEFAULT_CONTEXT_WINDOW
        )
        self._context_window = window
        self._max_input_tokens = (
            max_input_tokens
            if max_input_tokens is not None and max_input_tokens < window
            else None
        )

    def _configure_base(
        self,
        *,
        context_window: int | None = None,
        max_input_tokens: int | None = None,
        **options: Unpack[ModelOptionKwargs],
    ) -> None:
        self._set_limits(context_window, max_input_tokens)
        self._options = ModelOptions.from_kwargs(**options)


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


_DEFAULT_MODEL_OPTIONS = ModelOptions()
_FOREIGN_BLOCK_TYPES = (ThinkingBlock, ServerToolUseBlock, ServerToolResultBlock)


def _pick(value: T | None, default: T | None) -> T | None:
    return default if value is None else value
