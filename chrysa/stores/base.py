from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from typing import Any, Self, TypeVar

from chrysa.stores._projection import (
    ALL_SEARCH_SCOPES,
    MessageIndexKind,
    ProjectedMessage,
    SearchHit,
    SearchScope,
    TurnSummary,
    build_turns,
    collect_session_hits,
    compile_literal_pattern,
    normalize_search_args,
    project_messages,
    split_window,
)
from chrysa.stores.codec import JsonCodec, PayloadCodec
from chrysa.stores.lock import InProcessSessionLock, SessionLock
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message, Usage, UserMessage
from chrysa.types.serde import from_data, to_data

T = TypeVar("T")

__all__ = [
    "ALL_SEARCH_SCOPES",
    "BaseKVStore",
    "BaseSessionStore",
    "CompactionRecord",
    "HistoryPage",
    "MessageIndexKind",
    "ModelContext",
    "ProjectedMessage",
    "SearchHit",
    "SearchScope",
    "SessionRecord",
    "StoredMessage",
    "TurnSummary",
    "decode_record",
    "encode_record",
    "new_compaction_id",
]


def new_compaction_id() -> str:
    return f"cmp_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    title: str = ""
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
    message: UserMessage
    id: str = field(default_factory=new_compaction_id)
    created_at: float = field(default_factory=time.time)
    usage: Usage | None = None


@dataclass(frozen=True)
class ModelContext:
    """Latest compaction (if any) plus the stored messages after its boundary."""

    compaction: CompactionRecord | None
    tail: tuple[StoredMessage, ...]

    @property
    def messages(self) -> tuple[Message, ...]:
        tail_messages = tuple(item.message for item in self.tail)
        if self.compaction is None:
            return tail_messages
        return (self.compaction.message, *tail_messages)


@dataclass(frozen=True)
class HistoryPage:
    messages: tuple[StoredMessage, ...]
    before_seq: int | None = None
    after_seq: int | None = None


def encode_record(codec: PayloadCodec, value: Any) -> bytes:
    return codec.encode(to_data(value))


def decode_record(codec: PayloadCodec, tp: type[T], raw: bytes) -> T:
    return from_data(tp, codec.decode(raw))


class BaseSessionStore(ABC):
    """Standard abstract base class for session persistence backends.

    Subclasses implement the primitive storage operations below; high-level
    operations (model context loading, bidirectional history paging, turn
    outline aggregation, session search, rewind, and fork) are provided here
    and may be overridden for backend-specific optimizations.
    """

    def __init__(
        self,
        codec: PayloadCodec | None = None,
        *,
        session_lock: SessionLock | None = None,
    ) -> None:
        self.codec: PayloadCodec = codec or JsonCodec()
        self.session_lock: SessionLock = session_lock or InProcessSessionLock()

    def acquire_session(self, session_id: str) -> AbstractAsyncContextManager[None]:
        return self.session_lock.acquire(session_id)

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
    async def get_session(self, session_id: str) -> SessionRecord | None: ...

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
    async def delete_session(self, session_id: str) -> bool: ...

    @abstractmethod
    async def append_messages(
        self,
        session_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]: ...

    @abstractmethod
    async def get_messages(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]: ...

    @abstractmethod
    async def delete_messages_after(self, session_id: str, seq: int) -> int: ...

    @abstractmethod
    async def save_compaction(
        self, session_id: str, compaction: CompactionRecord
    ) -> None: ...

    @abstractmethod
    async def get_latest_compaction(
        self, session_id: str
    ) -> CompactionRecord | None: ...

    @abstractmethod
    async def list_compactions(self, session_id: str) -> list[CompactionRecord]: ...

    @abstractmethod
    async def delete_compactions_after(self, session_id: str, seq: int) -> int: ...

    @abstractmethod
    async def save_pending(
        self, session_id: str, pending: PendingInteraction
    ) -> None: ...

    @abstractmethod
    async def get_pending(
        self, session_id: str, interaction_id: str
    ) -> PendingInteraction | None: ...

    @abstractmethod
    async def list_pending(self, session_id: str) -> list[PendingInteraction]: ...

    @abstractmethod
    async def clear_pending(
        self, session_id: str, interaction_id: str | None = None
    ) -> bool: ...

    async def get_model_context(self, session_id: str) -> ModelContext:
        compaction = await self.get_latest_compaction(session_id)
        after_seq = compaction.up_to_seq if compaction is not None else 0
        tail = await self.get_messages(session_id, after_seq=after_seq)
        return ModelContext(compaction=compaction, tail=tuple(tail))

    async def get_history(
        self,
        session_id: str,
        *,
        before_seq: int | None = None,
        after_seq: int | None = None,
        around_seq: int | None = None,
        limit: int = 50,
    ) -> HistoryPage:
        _validate_history_args(before_seq, after_seq, around_seq, limit)
        if around_seq is not None:
            return await self._page_around(session_id, around_seq, limit)
        if after_seq is not None:
            return await self._page_after(session_id, after_seq, limit)
        return await self._page_before(session_id, before_seq, limit)

    async def list_turns(
        self, session_id: str, *, preview_chars: int = 200
    ) -> list[TurnSummary]:
        if preview_chars <= 0:
            raise ValueError("preview_chars must be > 0")
        max_seq, entries = await self._load_projected(session_id)
        return (
            build_turns(entries, max_seq=max_seq, preview_chars=preview_chars)
            if max_seq > 0
            else []
        )

    async def search(
        self,
        query: str,
        *,
        scopes: Collection[SearchScope] = ALL_SEARCH_SCOPES,
        workspace: str | None = None,
        session_id: str | None = None,
        per_session_limit: int | None = None,
        snippet_chars: int = 160,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SearchHit]:
        normalized = normalize_search_args(
            query,
            scopes=scopes,
            per_session_limit=per_session_limit,
            snippet_chars=snippet_chars,
            limit=limit,
            offset=offset,
        )
        if normalized is None:
            return []
        needle, scope_set = normalized
        pattern = compile_literal_pattern(needle)
        need_messages = bool(scope_set & {"input", "output"})

        async def hits_for(session: SessionRecord) -> list[SearchHit]:
            entries = (
                (await self._load_projected(session.session_id))[1]
                if need_messages
                else []
            )
            return collect_session_hits(
                session,
                entries,
                pattern=pattern,
                scopes=scope_set,
                per_session_limit=per_session_limit,
                snippet_chars=snippet_chars,
            )

        if session_id is not None:
            session = await self.get_session(session_id)
            if session is None or (
                workspace is not None and session.workspace != workspace
            ):
                return []
            return (await hits_for(session))[offset : offset + limit]

        target_count = offset + limit
        hits: list[SearchHit] = []
        batch_size = 100
        batch_offset = 0
        while len(hits) < target_count:
            batch = await self.list_sessions(
                workspace=workspace, limit=batch_size, offset=batch_offset
            )
            for session in batch:
                hits.extend(await hits_for(session))
                if len(hits) >= target_count:
                    break
            if len(batch) < batch_size:
                break
            batch_offset += batch_size
        return hits[offset : offset + limit]

    async def rewind(self, session_id: str, up_to_seq: int) -> int:
        if up_to_seq < 0:
            raise ValueError("up_to_seq must be >= 0")
        async with self.acquire_session(session_id):
            deleted = await self.delete_messages_after(session_id, up_to_seq)
            await self.delete_compactions_after(session_id, up_to_seq)
            await self.clear_pending(session_id)
            return deleted

    async def fork(
        self,
        source_session_id: str,
        target_session_id: str,
        *,
        up_to_seq: int | None = None,
        title: str | None = None,
        workspace: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> SessionRecord:
        if source_session_id == target_session_id:
            raise ValueError("source_session_id and target_session_id must differ")
        source = await self.get_session(source_session_id)
        if source is None:
            raise KeyError(f"Source session not found: {source_session_id!r}")
        if await self.get_session(target_session_id) is not None:
            raise ValueError(f"Target session already exists: {target_session_id!r}")

        before_seq = up_to_seq + 1 if up_to_seq is not None else None
        copied_rows = await self.get_messages(source_session_id, before_seq=before_seq)
        target_workspace = source.workspace if workspace is None else workspace
        now = time.time()
        await self.upsert_session(
            SessionRecord(
                session_id=target_session_id,
                title=source.title if title is None else title,
                workspace=target_workspace,
                created_at=now,
                updated_at=now,
                meta=source.meta if meta is None else meta,
            )
        )

        if copied_rows:
            await self.append_messages(
                target_session_id,
                [row.message for row in copied_rows],
                workspace=target_workspace,
            )
            max_seq = copied_rows[-1].seq
            for compaction in await self.list_compactions(source_session_id):
                if compaction.up_to_seq <= max_seq:
                    await self.save_compaction(
                        target_session_id,
                        replace(compaction, id=new_compaction_id()),
                    )

        saved = await self.get_session(target_session_id)
        assert saved is not None
        return saved

    async def _load_projected(
        self, session_id: str
    ) -> tuple[int, list[ProjectedMessage]]:
        rows = await self.get_messages(session_id)
        return (rows[-1].seq, project_messages(rows)) if rows else (0, [])

    async def _page_around(
        self, session_id: str, around_seq: int, limit: int
    ) -> HistoryPage:
        left_all = (
            await self.get_messages(
                session_id, before_seq=around_seq + 1, limit=limit + 1, reverse=True
            )
        )[::-1]
        right_all = await self.get_messages(
            session_id, after_seq=around_seq, limit=limit + 1
        )
        if not left_all and not right_all:
            return HistoryPage(messages=())
        left_keep, right_keep = split_window(
            len(left_all), len(right_all), limit, (limit + 1) // 2
        )
        kept_left = left_all[-left_keep:] if left_keep else []
        page_rows = [*kept_left, *right_all[:right_keep]]
        return HistoryPage(
            messages=tuple(page_rows),
            before_seq=page_rows[0].seq if len(left_all) > left_keep else None,
            after_seq=page_rows[-1].seq if len(right_all) > right_keep else None,
        )

    async def _page_after(
        self, session_id: str, after_seq: int, limit: int
    ) -> HistoryPage:
        rows = await self.get_messages(session_id, after_seq=after_seq, limit=limit + 1)
        if not rows:
            return HistoryPage(messages=())
        page_rows = rows[:limit]
        has_older = bool(
            await self.get_messages(
                session_id, before_seq=page_rows[0].seq, limit=1, reverse=True
            )
        )
        return HistoryPage(
            messages=tuple(page_rows),
            before_seq=page_rows[0].seq if has_older else None,
            after_seq=page_rows[-1].seq if len(rows) > limit else None,
        )

    async def _page_before(
        self, session_id: str, before_seq: int | None, limit: int
    ) -> HistoryPage:
        rows = await self.get_messages(
            session_id, before_seq=before_seq, limit=limit + 1, reverse=True
        )
        if not rows:
            return HistoryPage(messages=())
        page_rows = rows[:limit][::-1]
        has_newer = before_seq is not None and bool(
            await self.get_messages(session_id, after_seq=page_rows[-1].seq, limit=1)
        )
        return HistoryPage(
            messages=tuple(page_rows),
            before_seq=page_rows[0].seq if len(rows) > limit else None,
            after_seq=page_rows[-1].seq if has_newer else None,
        )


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


def _validate_history_args(
    before_seq: int | None,
    after_seq: int | None,
    around_seq: int | None,
    limit: int,
) -> None:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if (
        (before_seq is not None) + (after_seq is not None) + (around_seq is not None)
    ) > 1:
        raise ValueError("before_seq, after_seq, and around_seq are mutually exclusive")
    if (before_seq is not None and before_seq < 1) or (
        around_seq is not None and around_seq < 1
    ):
        raise ValueError("before_seq and around_seq must be >= 1")
    if after_seq is not None and after_seq < 0:
        raise ValueError("after_seq must be >= 0")
