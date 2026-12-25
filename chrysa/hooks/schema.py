from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias

from chrysa.types.messages import Message
from chrysa.types.paths import workspace_temp_dir
from chrysa.types.xml import REMINDER_TAG, render_tagged

HookEvent: TypeAlias = Literal[
    "SessionStart",
    "UserPromptSubmit",
    "Compact",
    "PreToolUse",
    "PostToolUse",
    "Stop",
]

TOOL_FILTERED_EVENTS: frozenset[HookEvent] = frozenset({"PreToolUse", "PostToolUse"})


@dataclass(frozen=True)
class HookContext:
    event: HookEvent
    session_id: str
    workspace: str = ""
    messages: tuple[Message, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)

    def temp_dir(self, *parts: str) -> Path:
        return workspace_temp_dir(self.workspace, *parts)


@dataclass(frozen=True)
class HookBlock:
    reason: str = ""


@dataclass(frozen=True)
class HookAdditionalContext:
    text: str
    tag: str | None = REMINDER_TAG
    key: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        return render_tagged(self.tag, self.text)


HookResult: TypeAlias = HookBlock | HookAdditionalContext | None
