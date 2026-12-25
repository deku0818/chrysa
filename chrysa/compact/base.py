from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chrysa.llm.base import BaseModelClient, ModelRequest
from chrysa.stores.base import CompactionRecord, ModelContext, StoredMessage
from chrysa.types import (
    COMPACT_TAG,
    PRE_COMPACT_USAGE_IDS_KEY,
    AssistantMessage,
    Message,
    Usage,
    UserMessage,
    wrap_tag,
)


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

    def build_record(
        self,
        tail: Sequence[StoredMessage],
        up_to_seq: int,
        summary_text: str,
        *,
        usage: Usage | None = None,
    ) -> CompactionRecord:
        stale_ids = [
            item.message.id
            for item in tail
            if item.seq > up_to_seq
            and isinstance(item.message, AssistantMessage)
            and item.message.usage is not None
        ]
        meta = {PRE_COMPACT_USAGE_IDS_KEY: stale_ids} if stale_ids else None
        return CompactionRecord(
            up_to_seq=up_to_seq,
            message=UserMessage.synthetic(
                wrap_tag(COMPACT_TAG, summary_text), meta=meta
            ),
            usage=usage,
        )
