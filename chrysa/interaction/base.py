from __future__ import annotations

from typing import Protocol, runtime_checkable

from chrysa.types.interaction import (
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)


@runtime_checkable
class InteractionChannel(Protocol):
    """Protocol for suspending execution on external input."""

    async def request(
        self, session_id: str, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal: ...
