from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Self, TypeVar

from chrysa.stores.codec import JsonCodec, PayloadCodec
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message
from chrysa.types.serde import from_data, to_data

T = TypeVar("T")


def new_compaction_id() -> str:
    return f"cmp_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class SessionRecord:
    thread_id: str
    workspace: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    message_count: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredMessage:
    seq: int
    message: Message
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class CompactionRecord:
    up_to_seq: int
    message: Message
    anchor_seq: int = 0
    id: str = field(default_factory=new_compaction_id)
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ActiveContext:
    """Latest compaction (if any) plus the stored messages after its boundary."""

    compaction: CompactionRecord | None
    tail: tuple[StoredMessage, ...]


@dataclass(frozen=True)
class HistoryPage:
    messages: tuple[StoredMessage, ...]
    next_cursor: int | None = None


def encode_record(codec: PayloadCodec, value: Any) -> bytes:
    return codec.encode(to_data(value))


def decode_record(codec: PayloadCodec, tp: type[T], raw: bytes) -> T:
    return from_data(tp, codec.decode(raw))


class BaseSessionStore(ABC):
    """Standard abstract base class for session persistence backends.

    Subclasses implement the primitive storage operations below; high-level
    operations (active context loading, history paging, rewind, and fork) are
    provided here and may be overridden for backend-specific optimizations.
    """

    def __init__(self, codec: PayloadCodec | None = None) -> None:
        self.codec: PayloadCodec = codec or JsonCodec()

    async def setup(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> Self:
        await self.setup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    # ── Session metadata primitives ──

    @abstractmethod
    async def get_session(self, thread_id: str) -> SessionRecord | None: ...

    @abstractmethod
    async def upsert_session(self, record: SessionRecord) -> None: ...

    @abstractmethod
    async def list_sessions(
        self,
        *,
        workspace: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SessionRecord]: ...

    @abstractmethod
    async def delete_session(self, thread_id: str) -> bool: ...

    # ── Message log primitives (1-based monotonic seq per thread) ──

    @abstractmethod
    async def append_messages(
        self,
        thread_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]: ...

    @abstractmethod
    async def get_messages(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]: ...

    @abstractmethod
    async def delete_messages_after(self, thread_id: str, seq: int) -> int: ...

    # ── Compaction boundary primitives ──

    @abstractmethod
    async def save_compaction(
        self, thread_id: str, compaction: CompactionRecord
    ) -> None: ...

    @abstractmethod
    async def get_latest_compaction(
        self, thread_id: str
    ) -> CompactionRecord | None: ...

    @abstractmethod
    async def list_compactions(self, thread_id: str) -> list[CompactionRecord]: ...

    @abstractmethod
    async def delete_compactions_after(self, thread_id: str, seq: int) -> int: ...

    # ── Pending durable interaction primitives ──

    @abstractmethod
    async def save_pending(
        self, thread_id: str, pending: PendingInteraction
    ) -> None: ...

    @abstractmethod
    async def get_pending(
        self, thread_id: str, interaction_id: str
    ) -> PendingInteraction | None: ...

    @abstractmethod
    async def list_pending(self, thread_id: str) -> list[PendingInteraction]: ...

    @abstractmethod
    async def clear_pending(
        self, thread_id: str, interaction_id: str | None = None
    ) -> bool: ...

    # ── High-level operations shared across all backends ──

    async def load_active(self, thread_id: str) -> ActiveContext:
        compaction = await self.get_latest_compaction(thread_id)
        after_seq = compaction.up_to_seq if compaction is not None else 0
        tail = await self.get_messages(thread_id, after_seq=after_seq)
        return ActiveContext(compaction=compaction, tail=tuple(tail))

    async def page_history(
        self,
        thread_id: str,
        *,
        before_seq: int | None = None,
        limit: int = 50,
    ) -> HistoryPage:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        rows = await self.get_messages(
            thread_id,
            before_seq=before_seq,
            limit=limit + 1,
            reverse=True,
        )
        page_rows = rows[:limit][::-1]
        next_cursor = page_rows[0].seq if len(rows) > limit else None
        return HistoryPage(messages=tuple(page_rows), next_cursor=next_cursor)

    async def rewind(self, thread_id: str, up_to_seq: int) -> int:
        if up_to_seq < 0:
            raise ValueError("up_to_seq must be >= 0")
        deleted = await self.delete_messages_after(thread_id, up_to_seq)
        await self.delete_compactions_after(thread_id, up_to_seq)
        await self.clear_pending(thread_id)
        return deleted

    async def fork(
        self,
        source_thread_id: str,
        target_thread_id: str,
        *,
        up_to_seq: int | None = None,
        workspace: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> SessionRecord:
        if source_thread_id == target_thread_id:
            raise ValueError("source_thread_id and target_thread_id must differ")
        source = await self.get_session(source_thread_id)
        if source is None:
            raise KeyError(f"Source session not found: {source_thread_id!r}")
        if await self.get_session(target_thread_id) is not None:
            raise ValueError(f"Target session already exists: {target_thread_id!r}")

        before_seq = up_to_seq + 1 if up_to_seq is not None else None
        copied_rows = await self.get_messages(source_thread_id, before_seq=before_seq)
        target_workspace = source.workspace if workspace is None else workspace
        now = time.time()
        await self.upsert_session(
            SessionRecord(
                thread_id=target_thread_id,
                workspace=target_workspace,
                created_at=now,
                updated_at=now,
                meta=source.meta if meta is None else meta,
            )
        )

        if copied_rows:
            await self.append_messages(
                target_thread_id,
                [row.message for row in copied_rows],
                workspace=target_workspace,
            )
            max_seq = copied_rows[-1].seq
            for compaction in await self.list_compactions(source_thread_id):
                if compaction.up_to_seq <= max_seq:
                    await self.save_compaction(
                        target_thread_id,
                        replace(
                            compaction,
                            id=new_compaction_id(),
                            anchor_seq=min(compaction.anchor_seq, max_seq),
                        ),
                    )

        saved = await self.get_session(target_thread_id)
        assert saved is not None
        return saved


class BaseKVStore(ABC):
    """Standard abstract base class for namespaced JSON key-value storage."""

    def __init__(self, codec: PayloadCodec | None = None) -> None:
        self.codec: PayloadCodec = codec or JsonCodec()

    async def setup(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> Self:
        await self.setup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @abstractmethod
    async def get(
        self, namespace: tuple[str, ...], key: str
    ) -> dict[str, Any] | None: ...

    @abstractmethod
    async def put(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None: ...

    @abstractmethod
    async def delete(self, namespace: tuple[str, ...], key: str) -> bool: ...

    @abstractmethod
    async def list_keys(
        self, namespace: tuple[str, ...], *, prefix: str = ""
    ) -> list[str]: ...

    @abstractmethod
    async def clear_namespace(self, namespace: tuple[str, ...]) -> int: ...
