from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chrysa.llm.base import BaseModelClient, ModelRequest
from chrysa.stores.base import CompactionRecord, ModelContext
from chrysa.types.messages import Message


class BaseCompactor(ABC):
    """Standard abstract base class for context compaction strategies."""

    @abstractmethod
    def should_compact(
        self,
        context: ModelContext,
        *,
        model: BaseModelClient,
        pending: Sequence[Message] = (),
        force: bool = False,
    ) -> bool: ...

    @abstractmethod
    async def compact(
        self,
        context: ModelContext,
        *,
        model: BaseModelClient,
        base_request: ModelRequest,
        force: bool = False,
        keep_recent: bool = True,
    ) -> CompactionRecord | None: ...
