from __future__ import annotations

from chrysa.interaction.base import InteractionChannel
from chrysa.stores.base import BaseSessionStore
from chrysa.types.interaction import (
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)


class DurableInteractionChannel(InteractionChannel):
    """Persists the pending interaction to BaseSessionStore and signals a clean pause.

    Ideal for stateless HTTP endpoints, multi-replica servers, and async IM
    channels where the user's answer arrives in a separate request or process.
    """

    def __init__(self, store: BaseSessionStore) -> None:
        self._store = store

    async def request(
        self, session_id: str, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal:
        await self._store.save_pending(session_id, pending)
        return PauseSignal(pending)
