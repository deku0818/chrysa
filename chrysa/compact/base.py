from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chrysa.llm.base import BaseModelClient, ModelRequest
from chrysa.stores.base import ActiveContext, CompactionRecord
from chrysa.types.messages import Message


def active_messages(active: ActiveContext) -> list[Message]:
    """Assemble the active context messages from the latest compaction and tail."""
    tail = [s.message for s in active.tail]
    if active.compaction is None:
        return tail
    return [active.compaction.message, *tail]


class BaseCompactor(ABC):
    """Standard abstract base class for context compaction strategies."""

    @abstractmethod
    def should_compact(
        self,
        active: ActiveContext,
        *,
        model: BaseModelClient,
        pending: Sequence[Message] = (),
        force: bool = False,
    ) -> bool: ...

    @abstractmethod
    async def compact(
        self,
        active: ActiveContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
    ) -> CompactionRecord | None: ...
