from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import (
    AssistantMessage,
    ToolResultMessage,
    Usage,
    UserMessage,
)


@dataclass(frozen=True)
class TurnStartEvent:
    session_id: str
    user_message_id: str


@dataclass(frozen=True)
class TextDeltaEvent:
    delta: str


@dataclass(frozen=True)
class ThinkingDeltaEvent:
    delta: str


@dataclass(frozen=True)
class ToolCallGeneratingEvent:
    tool_call_id: str
    tool_name: str
    arguments_delta: str


@dataclass(frozen=True)
class ToolCallStartEvent:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallEndEvent:
    tool_call_id: str
    tool_name: str
    result: ToolResultMessage


@dataclass(frozen=True)
class SearchStartEvent:
    call_id: str
    query: str = ""


@dataclass(frozen=True)
class SearchEndEvent:
    call_id: str
    sources: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class UsageEvent:
    usage: Usage


@dataclass(frozen=True)
class CompactStartEvent:
    session_id: str
    force: bool = False


@dataclass(frozen=True)
class CompactedEvent:
    up_to_seq: int
    message_id: str


@dataclass(frozen=True)
class CompactEndEvent:
    session_id: str
    ok: bool
    compacted: bool = False


@dataclass(frozen=True)
class InteractionRequestedEvent:
    pending: PendingInteraction


@dataclass(frozen=True)
class InteractionResolvedEvent:
    interaction_id: str
    decision: str


@dataclass(frozen=True)
class InterjectionEvent:
    session_id: str
    messages: tuple[UserMessage, ...]


@dataclass(frozen=True)
class TurnRollbackEvent:
    reason: str
    attempt: int = 0
    delay: float = 0.0


@dataclass(frozen=True)
class RunPausedEvent:
    session_id: str
    pending: PendingInteraction


@dataclass(frozen=True)
class TurnEndEvent:
    session_id: str
    assistant_message: AssistantMessage | None = None
    usage: Usage | None = None


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    code: str = ""


RuntimeEvent: TypeAlias = (
    TurnStartEvent
    | TextDeltaEvent
    | ThinkingDeltaEvent
    | ToolCallGeneratingEvent
    | ToolCallStartEvent
    | ToolCallEndEvent
    | SearchStartEvent
    | SearchEndEvent
    | UsageEvent
    | CompactStartEvent
    | CompactedEvent
    | CompactEndEvent
    | InteractionRequestedEvent
    | InteractionResolvedEvent
    | InterjectionEvent
    | TurnRollbackEvent
    | RunPausedEvent
    | TurnEndEvent
    | ErrorEvent
)
