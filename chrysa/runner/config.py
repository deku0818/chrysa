from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

from chrysa.tools.truncation import OverflowSink
from chrysa.types.events import RuntimeEvent
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import AssistantMessage, Usage, UserMessage

DEFAULT_CONTINUE_PROMPT = (
    "上一条回复因达到单次输出长度上限{limit_hint}而中断。"
    "请紧接上一条回复的末尾继续输出剩余内容，不要重复已输出的部分，也不要添加开场白或过渡语。"
)
DEFAULT_TOOL_TRUNCATION_PROMPT = (
    "上一次响应因达到单次输出长度上限{limit_hint}被截断，未完成的工具调用已被丢弃且未执行。"
    "请将过大的工具调用拆分为多次更小的步骤执行。"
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
    max_iterations: int = 500
    model_retries: int = 3
    model_retry_delay: float = 1.0
    model_retry_max_delay: float = 30.0
    max_tool_concurrency: int | None = 8
    continue_prompt: str = DEFAULT_CONTINUE_PROMPT
    tool_truncation_prompt: str = DEFAULT_TOOL_TRUNCATION_PROMPT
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

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be > 0")
        if self.model_retries < 0:
            raise ValueError("model_retries must be >= 0")
        if self.model_retry_delay < 0:
            raise ValueError("model_retry_delay must be >= 0")
        if self.model_retry_max_delay < 0:
            raise ValueError("model_retry_max_delay must be >= 0")
        if self.max_tool_concurrency is not None and self.max_tool_concurrency <= 0:
            raise ValueError("max_tool_concurrency must be > 0 or None")


@dataclass(frozen=True)
class RunResult:
    session_id: str
    assistant_message: AssistantMessage | None = None
    paused: PendingInteraction | None = None
    drained: bool = False
    usage: Usage | None = None
    events: tuple[RuntimeEvent, ...] = ()
