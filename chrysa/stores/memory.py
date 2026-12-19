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
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message


class InMemorySessionStore(BaseSessionStore):
    """Process-local store that still round-trips every record through the codec."""

    def __init__(self, codec: PayloadCodec | None = None) -> None:
        super().__init__(codec)
        self._sessions: dict[str, bytes] = {}
        self._messages: dict[str, list[tuple[int, bytes]]] = {}
        self._compactions: dict[str, list[tuple[str, int, bytes]]] = {}
        self._pending: dict[str, dict[str, bytes]] = {}

    def _decode_message(self, raw: bytes) -> StoredMessage:
        return decode_record(self.codec, StoredMessage, raw)

    async def get_session(self, thread_id: str) -> SessionRecord | None:
        raw = self._sessions.get(thread_id)
        return decode_record(self.codec, SessionRecord, raw) if raw else None

    async def upsert_session(self, record: SessionRecord) -> None:
        self._sessions[record.thread_id] = encode_record(self.codec, record)

    async def list_sessions(
        self,
        *,
        workspace: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SessionRecord]:
        items = [
            decode_record(self.codec, SessionRecord, raw)
            for raw in self._sessions.values()
        ]
        if workspace is not None:
            items = [s for s in items if s.workspace == workspace]
        items.sort(key=lambda s: (s.updated_at, s.thread_id), reverse=True)
        return items[offset : offset + limit]

    async def delete_session(self, thread_id: str) -> bool:
        self._messages.pop(thread_id, None)
        self._compactions.pop(thread_id, None)
        self._pending.pop(thread_id, None)
        return self._sessions.pop(thread_id, None) is not None

    async def append_messages(
        self,
        thread_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]:
        now = time.time()
        session = await self.get_session(thread_id) or SessionRecord(
            thread_id=thread_id, created_at=now
        )
        bucket = self._messages.setdefault(thread_id, [])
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
        thread_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]:
        rows = [
            raw
            for seq, raw in self._messages.get(thread_id, [])
            if seq > after_seq and (before_seq is None or seq < before_seq)
        ]
        if reverse:
            rows.reverse()
        return [self._decode_message(raw) for raw in rows[:limit]]

    async def delete_messages_after(self, thread_id: str, seq: int) -> int:
        rows = self._messages.get(thread_id, [])
        kept = [row for row in rows if row[0] <= seq]
        deleted = len(rows) - len(kept)
        self._messages[thread_id] = kept
        session = await self.get_session(thread_id)
        if deleted and session is not None:
            await self.upsert_session(
                replace(session, updated_at=time.time(), message_count=len(kept))
            )
        return deleted

    async def save_compaction(
        self, thread_id: str, compaction: CompactionRecord
    ) -> None:
        bucket = [
            item
            for item in self._compactions.get(thread_id, [])
            if item[0] != compaction.id
        ]
        bucket.append(
            (compaction.id, compaction.up_to_seq, encode_record(self.codec, compaction))
        )
        bucket.sort(key=lambda item: item[1])
        self._compactions[thread_id] = bucket

    async def get_latest_compaction(self, thread_id: str) -> CompactionRecord | None:
        bucket = self._compactions.get(thread_id)
        if not bucket:
            return None
        return decode_record(self.codec, CompactionRecord, bucket[-1][2])

    async def list_compactions(self, thread_id: str) -> list[CompactionRecord]:
        return [
            decode_record(self.codec, CompactionRecord, raw)
            for _, _, raw in self._compactions.get(thread_id, [])
        ]

    async def delete_compactions_after(self, thread_id: str, seq: int) -> int:
        bucket = self._compactions.get(thread_id, [])
        kept = [item for item in bucket if item[1] <= seq]
        self._compactions[thread_id] = kept
        return len(bucket) - len(kept)

    async def save_pending(self, thread_id: str, pending: PendingInteraction) -> None:
        self._pending.setdefault(thread_id, {})[pending.interaction_id] = encode_record(
            self.codec, pending
        )

    async def get_pending(
        self, thread_id: str, interaction_id: str
    ) -> PendingInteraction | None:
        raw = self._pending.get(thread_id, {}).get(interaction_id)
        return decode_record(self.codec, PendingInteraction, raw) if raw else None

    async def list_pending(self, thread_id: str) -> list[PendingInteraction]:
        return [
            decode_record(self.codec, PendingInteraction, raw)
            for raw in self._pending.get(thread_id, {}).values()
        ]

    async def clear_pending(
        self, thread_id: str, interaction_id: str | None = None
    ) -> bool:
        bucket = self._pending.get(thread_id, {})
        if interaction_id is None:
            self._pending.pop(thread_id, None)
            return bool(bucket)
        return bucket.pop(interaction_id, None) is not None


class InMemoryKVStore(BaseKVStore):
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
