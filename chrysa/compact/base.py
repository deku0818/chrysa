from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chrysa.llm.base import BaseModelClient, ModelRequest
from chrysa.stores.base import ActiveContext, CompactionRecord
from chrysa.types.messages import Message


class BaseCompactor(ABC):
    """Standard abstract base class for context compaction strategies."""

    @abstractmethod
    def should_compact(
        self,
        active_messages: Sequence[Message],
        *,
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
