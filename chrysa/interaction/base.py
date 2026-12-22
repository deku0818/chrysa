from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias, runtime_checkable

from chrysa.tools.base import ToolContext
from chrysa.types.interaction import (
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)
from chrysa.types.messages import ToolCall


@dataclass(frozen=True)
class Allow:
    pass


@dataclass(frozen=True)
class Deny:
    reason: str = ""


@dataclass(frozen=True)
class Ask:
    request: InteractionRequest


AuthDecision: TypeAlias = Allow | Deny | Ask


@runtime_checkable
class ToolAuthorizer(Protocol):
    async def authorize(self, call: ToolCall, ctx: ToolContext) -> AuthDecision: ...


class AllowAllAuthorizer:
    async def authorize(self, call: ToolCall, ctx: ToolContext) -> AuthDecision:
        return Allow()


@runtime_checkable
class InteractionChannel(Protocol):
    """Protocol for suspending execution on external input."""

    async def request(
        self, session_id: str, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal: ...
