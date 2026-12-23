from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

SYNTHETIC_META_KEY = "synthetic"


def new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ImageBlock:
    source_type: Literal["url", "base64"]
    data: str
    media_type: str = ""
    type: Literal["image"] = "image"


@dataclass(frozen=True)
class DocumentBlock:
    source_type: Literal["url", "base64"]
    data: str
    media_type: str = "application/pdf"
    filename: str = ""
    type: Literal["document"] = "document"


@dataclass(frozen=True)
class ThinkingBlock:
    text: str = ""
    signature: str = ""
    redacted_data: str = ""
    type: Literal["thinking"] = "thinking"


@dataclass(frozen=True)
class ServerToolUseBlock:
    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)
    type: Literal["server_tool_use"] = "server_tool_use"


@dataclass(frozen=True)
class ServerToolResultBlock:
    tool_use_id: str
    name: str = ""
    sources: tuple[dict[str, str], ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)
    type: Literal["server_tool_result"] = "server_tool_result"


ContentBlock: TypeAlias = (
    TextBlock
    | ImageBlock
    | DocumentBlock
    | ThinkingBlock
    | ServerToolUseBlock
    | ServerToolResultBlock
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int | None = None

    @property
    def window_tokens(self) -> int:
        if self.total_tokens is not None:
            return self.total_tokens
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        total = (
            self.total_tokens + other.total_tokens
            if self.total_tokens is not None and other.total_tokens is not None
            else None
        )
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            total_tokens=total,
        )


@dataclass(frozen=True)
class UserMessage:
    content: tuple[ContentBlock, ...] = ()
    injected: tuple[ContentBlock, ...] = ()
    id: str = field(default_factory=new_message_id)
    meta: dict[str, Any] = field(default_factory=dict)
    role: Literal["user"] = "user"

    @property
    def wire_content(self) -> tuple[ContentBlock, ...]:
        return (*self.injected, *self.content)

    @classmethod
    def from_content(
        cls,
        content: str | Sequence[ContentBlock],
        *,
        injected: str | Sequence[ContentBlock] = (),
        id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> UserMessage:
        return cls(
            content=_normalize_blocks(content),
            injected=_normalize_blocks(injected),
            id=id if id is not None else new_message_id(),
            meta=dict(meta or {}),
        )

    @classmethod
    def synthetic(cls, text: str, meta: dict[str, Any] | None = None) -> UserMessage:
        return cls(
            injected=_normalize_blocks(text),
            meta={**(meta or {}), SYNTHETIC_META_KEY: True},
        )


@dataclass(frozen=True)
class AssistantMessage:
    content: tuple[ContentBlock, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage | None = None
    finish_reason: str = ""
    origin: tuple[str, ...] = ()
    provider_extra: dict[str, Any] = field(default_factory=dict)
    interrupted: bool = False
    id: str = field(default_factory=new_message_id)
    meta: dict[str, Any] = field(default_factory=dict)
    role: Literal["assistant"] = "assistant"

    @classmethod
    def from_content(
        cls,
        content: str | Sequence[ContentBlock],
        *,
        tool_calls: Sequence[ToolCall] = (),
        usage: Usage | None = None,
        finish_reason: str = "",
    ) -> AssistantMessage:
        return cls(
            content=_normalize_blocks(content),
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
        )


@dataclass(frozen=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: tuple[ContentBlock, ...] = ()
    is_error: bool = False
    id: str = field(default_factory=new_message_id)
    meta: dict[str, Any] = field(default_factory=dict)
    role: Literal["tool"] = "tool"

    @classmethod
    def from_content(
        cls,
        tool_call_id: str,
        tool_name: str,
        content: str | Sequence[ContentBlock],
        *,
        is_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> ToolResultMessage:
        return cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            content=_normalize_blocks(content),
            is_error=is_error,
            meta=dict(meta or {}),
        )


Message: TypeAlias = UserMessage | AssistantMessage | ToolResultMessage


def blocks_text(blocks: Iterable[ContentBlock]) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def has_media(blocks: Iterable[ContentBlock]) -> bool:
    return any(isinstance(b, (ImageBlock, DocumentBlock)) for b in blocks)


def is_real_user_turn(message: Message) -> bool:
    return isinstance(message, UserMessage) and not message.meta.get(SYNTHETIC_META_KEY)


def text_content(message: Message, *, include_injected: bool = False) -> str:
    blocks = (
        message.wire_content
        if include_injected and isinstance(message, UserMessage)
        else message.content
    )
    return blocks_text(blocks)


def thinking_content(message: AssistantMessage) -> str:
    return "".join(
        b.text for b in message.content if isinstance(b, ThinkingBlock) and b.text
    )


def _normalize_blocks(
    content: str | Sequence[ContentBlock],
) -> tuple[ContentBlock, ...]:
    if isinstance(content, str):
        return (TextBlock(content),) if content else ()
    return tuple(content)
