from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from chrysa.tools.truncation import OverflowSink
from chrysa.types.events import RuntimeEvent
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import AssistantMessage, Usage, UserMessage

DEFAULT_RETRY_PROMPT = (
    "Your previous response was cut off due to the output token limit. "
    "Continue cleanly without repeating already completed content."
)


class DrainToken:
    """Cooperative shutdown signal checked at clean loop step boundaries."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str = ""

    @property
    def is_draining(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def request_drain(self, reason: str = "shutdown") -> None:
        self._reason = reason
        self._event.set()

    async def wait(self) -> None:
        await self._event.wait()


class Inbox:
    """Queue for mid-run user interjections delivered at step boundaries."""

    def __init__(self) -> None:
        self._items: deque[UserMessage] = deque()

    def push(self, message: str | UserMessage) -> UserMessage:
        base = (
            UserMessage.from_content(message) if isinstance(message, str) else message
        )
        msg = replace(base, meta={**base.meta, "is_interjection": True})
        self._items.append(msg)
        return msg

    def drain(self) -> list[UserMessage]:
        out = list(self._items)
        self._items.clear()
        return out


@dataclass
class RunContext:
    session_id: str
    workspace: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    inbox: Inbox | None = None
    drain_token: DrainToken | None = None


@dataclass(frozen=True)
class RunOptions:
    system_prompt: str | None = None
    max_iterations: int = 50
    output_retries: int = 4
    stream_retries: int = 0
    stream_retry_delay: float = 1.0
    retry_prompt: str = DEFAULT_RETRY_PROMPT
    tool_max_bytes: int = 64_000
    round_max_bytes: int | None = 200_000
    overflow_sink: OverflowSink | None = None
    cache_control: dict[str, Any] | None = None
    builtin_tools: tuple[dict[str, Any], ...] = ()
    max_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    provider_options: dict[str, Any] = field(default_factory=dict)
    enabled_tools: tuple[str, ...] | None = None
    disabled_tools: tuple[str, ...] | None = None
    batch_tool_approvals: bool = False


@dataclass(frozen=True)
class RunResult:
    session_id: str
    assistant_message: AssistantMessage | None = None
    paused: PendingInteraction | None = None
    drained: bool = False
    usage: Usage | None = None
    events: tuple[RuntimeEvent, ...] = ()
