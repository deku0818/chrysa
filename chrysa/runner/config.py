from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypeAlias

from chrysa.types.events import RuntimeEvent
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import AssistantMessage, ContentBlock, Usage, UserMessage

InboxMode: TypeAlias = Literal["interject", "queue"]

DEFAULT_CONTINUE_PROMPT = (
    "上一条回复因达到单次输出长度上限{limit_hint}而中断。"
    "请紧接上一条回复的末尾继续输出剩余内容，不要重复已输出的部分，也不要添加开场白或过渡语。"
)
DEFAULT_TOOL_TRUNCATION_PROMPT = (
    "上一次响应因达到单次输出长度上限{limit_hint}被截断，未完成的工具调用已被丢弃且未执行。"
    "请将过大的工具调用拆分为多次更小的步骤执行。"
)


@dataclass(frozen=True)
class RunnerConfig:
    max_iterations: int = 500
    max_retries: int = 3
    max_continuations: int = 3
    retry_delay: float = 1.0
    retry_max_delay: float = 30.0
    max_tool_concurrency: int | None = 8
    batch_tool_approvals: bool = False
    compact_failure_threshold: int = 3
    compact_cooldown: float = 60.0
    continue_prompt: str = DEFAULT_CONTINUE_PROMPT
    tool_truncation_prompt: str = DEFAULT_TOOL_TRUNCATION_PROMPT

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.max_continuations < 0:
            raise ValueError("max_continuations must be >= 0")
        if self.retry_delay < 0:
            raise ValueError("retry_delay must be >= 0")
        if self.retry_max_delay < 0:
            raise ValueError("retry_max_delay must be >= 0")
        if self.max_tool_concurrency is not None and self.max_tool_concurrency <= 0:
            raise ValueError("max_tool_concurrency must be > 0 or None")
        if self.compact_failure_threshold < 0:
            raise ValueError("compact_failure_threshold must be >= 0")
        if self.compact_cooldown < 0:
            raise ValueError("compact_cooldown must be >= 0")


@dataclass(frozen=True)
class RunContext:
    workspace: str | Path | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    inbox: Inbox | None = None
    drain_token: DrainToken | None = None

    def __post_init__(self) -> None:
        if isinstance(self.workspace, Path):
            object.__setattr__(self, "workspace", str(self.workspace))


@dataclass(frozen=True)
class RunResult:
    session_id: str
    assistant_message: AssistantMessage | None = None
    paused: PendingInteraction | None = None
    drained: bool = False
    usage: Usage | None = None
    events: tuple[RuntimeEvent, ...] = ()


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
    """Dual queue for mid-run interjections and post-turn queued follow-ups."""

    def __init__(self) -> None:
        self._interjections: deque[UserMessage] = deque()
        self._queued: deque[UserMessage] = deque()

    @property
    def queued(self) -> tuple[UserMessage, ...]:
        return tuple(self._queued)

    def push(
        self,
        message: str | UserMessage,
        *,
        mode: InboxMode = "interject",
    ) -> UserMessage:
        if mode not in ("interject", "queue"):
            raise ValueError(f"Unsupported inbox mode: {mode!r}")
        base = (
            UserMessage.from_content(message) if isinstance(message, str) else message
        )
        msg = replace(base, meta=_tag_mode_meta(base.meta, mode))
        if mode == "interject":
            self._interjections.append(msg)
        else:
            self._queued.append(msg)
        return msg

    def update(
        self,
        message_id: str,
        content: str | Sequence[ContentBlock] | UserMessage,
    ) -> UserMessage | None:
        if (idx := self._queued_index(message_id)) is None:
            return None
        existing = self._queued[idx]
        updated = (
            replace(
                content,
                id=existing.id,
                meta=_tag_mode_meta(content.meta, "queue"),
            )
            if isinstance(content, UserMessage)
            else UserMessage.from_content(
                content,
                injected=existing.injected,
                id=existing.id,
                meta=existing.meta,
            )
        )
        self._queued[idx] = updated
        return updated

    def remove(self, message_id: str) -> UserMessage | None:
        if (idx := self._queued_index(message_id)) is None:
            return None
        removed = self._queued[idx]
        del self._queued[idx]
        return removed

    def promote(self, message_id: str) -> UserMessage | None:
        if (removed := self.remove(message_id)) is None:
            return None
        promoted = replace(removed, meta=_tag_mode_meta(removed.meta, "interject"))
        self._interjections.append(promoted)
        return promoted

    def drain_interjections(self) -> list[UserMessage]:
        out = list(self._interjections)
        self._interjections.clear()
        return out

    def drain_queued(self) -> list[UserMessage]:
        out = list(self._queued)
        self._queued.clear()
        return out

    def _queued_index(self, message_id: str) -> int | None:
        return next(
            (i for i, msg in enumerate(self._queued) if msg.id == message_id), None
        )


def _tag_mode_meta(meta: dict[str, Any], mode: InboxMode) -> dict[str, Any]:
    cleaned = {
        k: v for k, v in meta.items() if k not in ("is_interjection", "is_queued")
    }
    cleaned["is_interjection" if mode == "interject" else "is_queued"] = True
    return cleaned
