from __future__ import annotations

from abc import ABC, abstractmethod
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


class InteractionChannel(ABC):
    """Standard abstract base class for suspending execution on external input."""

    supports_approval: bool = True

    @abstractmethod
    async def request(
        self, thread_id: str, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal: ...
