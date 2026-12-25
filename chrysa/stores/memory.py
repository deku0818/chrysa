from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from chrysa.stores.base import (
    BaseKVStore,
    BaseSessionStore,
    CompactionRecord,
    SessionRecord,
    StoredMessage,
    decode_record,
    encode_record,
)
from chrysa.stores.codec import PayloadCodec
from chrysa.stores.lock import SessionLock
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message


class MemorySessionStore(BaseSessionStore):
    """Process-local store that still round-trips every record through the codec."""

    def __init__(
        self,
        codec: PayloadCodec | None = None,
        *,
        session_lock: SessionLock | None = None,
    ) -> None:
        super().__init__(codec, session_lock=session_lock)
        self._sessions: dict[str, bytes] = {}
        self._messages: dict[str, list[tuple[int, bytes]]] = {}
        self._compactions: dict[str, list[tuple[str, int, bytes]]] = {}
        self._pending: dict[str, dict[str, bytes]] = {}

    async def get_session(self, session_id: str) -> SessionRecord | None:
        raw = self._sessions.get(session_id)
        return decode_record(self.codec, SessionRecord, raw) if raw else None

    async def upsert_session(self, record: SessionRecord) -> None:
        existing = await self.get_session(record.session_id)
        normalized = replace(
            record,
            created_at=existing.created_at if existing else record.created_at,
            message_count=len(self._messages.get(record.session_id, [])),
        )
        self._sessions[record.session_id] = encode_record(self.codec, normalized)

    async def list_sessions(
        self, *, workspace: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SessionRecord]:
        items = [
            s
            for raw in self._sessions.values()
            if (s := decode_record(self.codec, SessionRecord, raw))
            and (workspace is None or s.workspace == workspace)
        ]
        items.sort(key=lambda s: (s.updated_at, s.session_id), reverse=True)
        return items[offset : offset + limit]

    async def delete_session(self, session_id: str) -> bool:
        self._messages.pop(session_id, None)
        self._compactions.pop(session_id, None)
        self._pending.pop(session_id, None)
        return self._sessions.pop(session_id, None) is not None

    async def append_messages(
        self,
        session_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]:
        now = time.time()
        session = await self.get_session(session_id) or SessionRecord(
            session_id=session_id, created_at=now
        )
        bucket = self._messages.setdefault(session_id, [])
        next_seq = bucket[-1][0] + 1 if bucket else 1
        appended = [
            StoredMessage(seq=next_seq + i, message=msg, created_at=now)
            for i, msg in enumerate(messages)
        ]
        bucket.extend((s.seq, encode_record(self.codec, s)) for s in appended)
        await self.upsert_session(
            replace(
                session,
                workspace=session.workspace if workspace is None else workspace,
                updated_at=now,
                message_count=len(bucket),
            )
        )
        return appended

    async def get_messages(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]:
        rows = [
            raw
            for seq, raw in self._messages.get(session_id, [])
            if seq > after_seq and (before_seq is None or seq < before_seq)
        ]
        if reverse:
            rows.reverse()
        return [decode_record(self.codec, StoredMessage, raw) for raw in rows[:limit]]

    async def delete_messages_after(self, session_id: str, seq: int) -> int:
        rows = self._messages.get(session_id, [])
        kept = [row for row in rows if row[0] <= seq]
        deleted = len(rows) - len(kept)
        self._messages[session_id] = kept
        session = await self.get_session(session_id)
        if deleted and session is not None:
            await self.upsert_session(
                replace(session, updated_at=time.time(), message_count=len(kept))
            )
        return deleted

    async def save_compaction(
        self, session_id: str, compaction: CompactionRecord
    ) -> None:
        bucket = [
            item
            for item in self._compactions.get(session_id, [])
            if item[0] != compaction.id
        ]
        bucket.append(
            (compaction.id, compaction.up_to_seq, encode_record(self.codec, compaction))
        )
        bucket.sort(key=lambda item: item[1])
        self._compactions[session_id] = bucket

    async def get_latest_compaction(self, session_id: str) -> CompactionRecord | None:
        bucket = self._compactions.get(session_id)
        return (
            decode_record(self.codec, CompactionRecord, bucket[-1][2])
            if bucket
            else None
        )

    async def list_compactions(self, session_id: str) -> list[CompactionRecord]:
        return [
            decode_record(self.codec, CompactionRecord, raw)
            for _, _, raw in self._compactions.get(session_id, [])
        ]

    async def delete_compactions_after(self, session_id: str, seq: int) -> int:
        bucket = self._compactions.get(session_id, [])
        self._compactions[session_id] = [item for item in bucket if item[1] <= seq]
        return len(bucket) - len(self._compactions[session_id])

    async def save_pending(self, session_id: str, pending: PendingInteraction) -> None:
        self._pending.setdefault(session_id, {})[pending.interaction_id] = (
            encode_record(self.codec, pending)
        )

    async def get_pending(
        self, session_id: str, interaction_id: str
    ) -> PendingInteraction | None:
        raw = self._pending.get(session_id, {}).get(interaction_id)
        return decode_record(self.codec, PendingInteraction, raw) if raw else None

    async def list_pending(self, session_id: str) -> list[PendingInteraction]:
        return sorted(
            (
                decode_record(self.codec, PendingInteraction, raw)
                for raw in self._pending.get(session_id, {}).values()
            ),
            key=lambda p: (p.created_at, p.interaction_id),
        )

    async def clear_pending(
        self, session_id: str, interaction_id: str | None = None
    ) -> bool:
        bucket = self._pending.get(session_id, {})
        if interaction_id is None:
            self._pending.pop(session_id, None)
            return bool(bucket)
        return bucket.pop(interaction_id, None) is not None


class MemoryKVStore(BaseKVStore):
    def __init__(self, codec: PayloadCodec | None = None) -> None:
        super().__init__(codec)
        self._data: dict[tuple[str, ...], dict[str, bytes]] = {}

    async def get(self, namespace: tuple[str, ...], key: str) -> dict[str, Any] | None:
        raw = self._data.get(namespace, {}).get(key)
        return self.codec.decode(raw) if raw is not None else None

    async def put(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None:
        self._data.setdefault(namespace, {})[key] = self.codec.encode(value)

    async def delete(self, namespace: tuple[str, ...], key: str) -> bool:
        return self._data.get(namespace, {}).pop(key, None) is not None

    async def list_keys(
        self, namespace: tuple[str, ...], *, prefix: str = ""
    ) -> list[str]:
        return sorted(k for k in self._data.get(namespace, {}) if k.startswith(prefix))

    async def clear_namespace(self, namespace: tuple[str, ...]) -> int:
        return len(self._data.pop(namespace, {}))
