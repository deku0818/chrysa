from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from chrysa.interaction.base import InteractionChannel
from chrysa.types.interaction import (
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)


class InProcessInteractionChannel(InteractionChannel):
    """Suspends the requesting coroutine in-process via asyncio.Future.

    Ideal for stateful long-lived connections (CLI, desktop apps, WebSocket
    gateways) where sibling tool calls can keep running concurrently while a
    specific call awaits user approval or clarification.
    """

    def __init__(
        self,
        *,
        on_request: Callable[[str, PendingInteraction], Awaitable[None]] | None = None,
    ) -> None:
        self._on_request = on_request
        self._pending: dict[str, asyncio.Future[InteractionResponse]] = {}

    @property
    def pending_ids(self) -> tuple[str, ...]:
        return tuple(self._pending)

    async def request(
        self, session_id: str, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal:
        fut: asyncio.Future[InteractionResponse] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[pending.interaction_id] = fut
        try:
            if self._on_request is not None:
                await self._on_request(session_id, pending)
            return await fut
        finally:
            self._pending.pop(pending.interaction_id, None)

    def resolve(self, response: InteractionResponse) -> bool:
        fut = self._pending.get(response.interaction_id)
        if fut is None or fut.done():
            return False
        fut.set_result(response)
        return True

    def cancel(
        self, interaction_id: str, *, decision: str = "cancel", stop: bool = True
    ) -> bool:
        return self.resolve(
            InteractionResponse(
                interaction_id=interaction_id, decision=decision, stop=stop
            )
        )

    def cancel_all(self, *, decision: str = "cancel", stop: bool = True) -> int:
        return sum(
            self.cancel(iid, decision=decision, stop=stop)
            for iid in list(self._pending)
        )
