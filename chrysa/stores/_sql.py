from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, TypeAlias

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

Row: TypeAlias = tuple[Any, ...]


@dataclass(frozen=True)
class TableSchema:
    name: str
    statements: tuple[str, ...]


def session_schemas(*, real: str, blob: str) -> tuple[TableSchema, ...]:
    return (
        TableSchema(
            "chrysa_sessions",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_sessions ("
                "session_id TEXT PRIMARY KEY, "
                "workspace TEXT NOT NULL DEFAULT '', "
                f"created_at {real} NOT NULL, "
                f"updated_at {real} NOT NULL, "
                "message_count INTEGER NOT NULL DEFAULT 0, "
                f"meta {blob} NOT NULL)",
                "CREATE INDEX IF NOT EXISTS idx_chrysa_sessions_workspace_updated "
                "ON chrysa_sessions (workspace, updated_at DESC, session_id DESC)",
                "CREATE INDEX IF NOT EXISTS idx_chrysa_sessions_updated "
                "ON chrysa_sessions (updated_at DESC, session_id DESC)",
            ),
        ),
        TableSchema(
            "chrysa_messages",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_messages ("
                "session_id TEXT NOT NULL "
                "REFERENCES chrysa_sessions(session_id) ON DELETE CASCADE, "
                "seq INTEGER NOT NULL, "
                f"created_at {real} NOT NULL, "
                f"payload {blob} NOT NULL, "
                "PRIMARY KEY (session_id, seq))",
            ),
        ),
        TableSchema(
            "chrysa_compactions",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_compactions ("
                "id TEXT PRIMARY KEY, "
                "session_id TEXT NOT NULL "
                "REFERENCES chrysa_sessions(session_id) ON DELETE CASCADE, "
                "up_to_seq INTEGER NOT NULL, "
                f"created_at {real} NOT NULL, "
                f"payload {blob} NOT NULL)",
                "CREATE INDEX IF NOT EXISTS idx_chrysa_compactions_session_seq "
                "ON chrysa_compactions (session_id, up_to_seq)",
            ),
        ),
        TableSchema(
            "chrysa_pending_interactions",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_pending_interactions ("
                "session_id TEXT NOT NULL "
                "REFERENCES chrysa_sessions(session_id) ON DELETE CASCADE, "
                "interaction_id TEXT NOT NULL, "
                f"created_at {real} NOT NULL, "
                f"payload {blob} NOT NULL, "
                "PRIMARY KEY (session_id, interaction_id))",
            ),
        ),
    )


def kv_schema(*, real: str, blob: str) -> TableSchema:
    return TableSchema(
        "chrysa_kv",
        (
            "CREATE TABLE IF NOT EXISTS chrysa_kv ("
            "namespace TEXT NOT NULL, "
            "key TEXT NOT NULL, "
            f"value {blob} NOT NULL, "
            f"updated_at {real} NOT NULL, "
            "PRIMARY KEY (namespace, key))",
        ),
    )


class SqlConnection(ABC):
    """Dialect primitives over one active connection; SQL uses ``?`` placeholders."""

    @abstractmethod
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int: ...

    @abstractmethod
    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None: ...

    @abstractmethod
    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Row]: ...


class SqlBackend(ABC):
    """Connection and transaction lifecycle strategy for a SQL dialect.

    SQLite holds a single connection behind a lock; PostgreSQL borrows from an
    ``AsyncConnectionPool`` (or serializes a single borrowed connection).
    """

    @abstractmethod
    async def open(self, schemas: Sequence[TableSchema]) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    def connection(self) -> AbstractAsyncContextManager[SqlConnection]: ...

    @abstractmethod
    def transaction(self) -> AbstractAsyncContextManager[SqlConnection]: ...


_SESSION_COLUMNS = "session_id, workspace, created_at, updated_at, message_count, meta"
_PENDING_ORDER = "ORDER BY created_at ASC, interaction_id ASC"


class SqlSessionStore(BaseSessionStore):
    def __init__(
        self,
        backend: SqlBackend,
        schemas: Sequence[TableSchema],
        *,
        codec: PayloadCodec | None = None,
        session_lock: SessionLock | None = None,
    ) -> None:
        super().__init__(codec, session_lock=session_lock)
        self._db = backend
        self._schemas = tuple(schemas)

    async def setup(self) -> None:
        await self._db.open(self._schemas)

    async def aclose(self) -> None:
        await self._db.close()

    def _session(self, row: Row) -> SessionRecord:
        session_id, workspace, created_at, updated_at, message_count, meta = row
        return SessionRecord(
            session_id=session_id,
            workspace=workspace,
            created_at=created_at,
            updated_at=updated_at,
            message_count=message_count,
            meta=self.codec.decode(bytes(meta)),
        )

    def _stored_message(self, row: Row) -> StoredMessage:
        seq, created_at, payload = row
        return StoredMessage(
            seq=seq,
            message=decode_record(self.codec, Message, bytes(payload)),
            created_at=created_at,
        )

    def _compaction(self, row: Row) -> CompactionRecord:
        return decode_record(self.codec, CompactionRecord, bytes(row[0]))

    def _pending(self, row: Row) -> PendingInteraction:
        return decode_record(self.codec, PendingInteraction, bytes(row[0]))

    async def get_session(self, session_id: str) -> SessionRecord | None:
        async with self._db.connection() as conn:
            row = await conn.fetchone(
                f"SELECT {_SESSION_COLUMNS} FROM chrysa_sessions WHERE session_id = ?",
                (session_id,),
            )
        return self._session(row) if row is not None else None

    async def upsert_session(self, record: SessionRecord) -> None:
        meta = self.codec.encode(record.meta)
        async with self._db.connection() as conn:
            await conn.execute(
                f"INSERT INTO chrysa_sessions ({_SESSION_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (session_id) DO UPDATE SET "
                "workspace = excluded.workspace, "
                "updated_at = excluded.updated_at, "
                "message_count = excluded.message_count, "
                "meta = excluded.meta",
                (
                    record.session_id,
                    record.workspace,
                    record.created_at,
                    record.updated_at,
                    record.message_count,
                    meta,
                ),
            )

    async def list_sessions(
        self,
        *,
        workspace: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SessionRecord]:
        where, params = (
            ("", ()) if workspace is None else ("WHERE workspace = ? ", (workspace,))
        )
        async with self._db.connection() as conn:
            rows = await conn.fetchall(
                f"SELECT {_SESSION_COLUMNS} FROM chrysa_sessions {where}"
                "ORDER BY updated_at DESC, session_id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            )
        return [self._session(row) for row in rows]

    async def delete_session(self, session_id: str) -> bool:
        async with self._db.connection() as conn:
            deleted = await conn.execute(
                "DELETE FROM chrysa_sessions WHERE session_id = ?", (session_id,)
            )
        return deleted > 0

    async def append_messages(
        self,
        session_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]:
        now = time.time()
        payloads = [encode_record(self.codec, message) for message in messages]
        empty_meta = self.codec.encode({})
        async with self._db.transaction() as conn:
            await conn.execute(
                f"INSERT INTO chrysa_sessions ({_SESSION_COLUMNS}) "
                "VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT (session_id) DO UPDATE SET "
                "workspace = COALESCE(?, chrysa_sessions.workspace)",
                (session_id, workspace or "", now, now, empty_meta, workspace),
            )
            row = await conn.fetchone(
                "SELECT COALESCE(MAX(seq), 0) FROM chrysa_messages WHERE session_id = ?",
                (session_id,),
            )
            assert row is not None
            first_seq = row[0] + 1
            for offset, payload in enumerate(payloads):
                await conn.execute(
                    "INSERT INTO chrysa_messages (session_id, seq, created_at, payload) "
                    "VALUES (?, ?, ?, ?)",
                    (session_id, first_seq + offset, now, payload),
                )
            await _refresh_message_count(conn, session_id, now)
        return [
            StoredMessage(seq=first_seq + offset, message=message, created_at=now)
            for offset, message in enumerate(messages)
        ]

    async def get_messages(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]:
        sql = "SELECT seq, created_at, payload FROM chrysa_messages WHERE session_id = ? AND seq > ?"
        params: list[Any] = [session_id, after_seq]
        if before_seq is not None:
            sql += " AND seq < ?"
            params.append(before_seq)
        sql += " ORDER BY seq DESC" if reverse else " ORDER BY seq ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        async with self._db.connection() as conn:
            rows = await conn.fetchall(sql, params)
        return [self._stored_message(row) for row in rows]

    async def delete_messages_after(self, session_id: str, seq: int) -> int:
        async with self._db.transaction() as conn:
            deleted = await conn.execute(
                "DELETE FROM chrysa_messages WHERE session_id = ? AND seq > ?",
                (session_id, seq),
            )
            if deleted:
                await _refresh_message_count(conn, session_id, time.time())
        return deleted

    async def save_compaction(
        self, session_id: str, compaction: CompactionRecord
    ) -> None:
        payload = encode_record(self.codec, compaction)
        async with self._db.connection() as conn:
            await conn.execute(
                "INSERT INTO chrysa_compactions "
                "(id, session_id, up_to_seq, created_at, payload) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (id) DO UPDATE SET "
                "up_to_seq = excluded.up_to_seq, payload = excluded.payload",
                (
                    compaction.id,
                    session_id,
                    compaction.up_to_seq,
                    compaction.created_at,
                    payload,
                ),
            )

    async def get_latest_compaction(self, session_id: str) -> CompactionRecord | None:
        async with self._db.connection() as conn:
            row = await conn.fetchone(
                "SELECT payload FROM chrysa_compactions WHERE session_id = ? "
                "ORDER BY up_to_seq DESC, created_at DESC LIMIT 1",
                (session_id,),
            )
        return self._compaction(row) if row is not None else None

    async def list_compactions(self, session_id: str) -> list[CompactionRecord]:
        async with self._db.connection() as conn:
            rows = await conn.fetchall(
                "SELECT payload FROM chrysa_compactions WHERE session_id = ? "
                "ORDER BY up_to_seq ASC, created_at ASC",
                (session_id,),
            )
        return [self._compaction(row) for row in rows]

    async def delete_compactions_after(self, session_id: str, seq: int) -> int:
        async with self._db.connection() as conn:
            return await conn.execute(
                "DELETE FROM chrysa_compactions WHERE session_id = ? AND up_to_seq > ?",
                (session_id, seq),
            )

    async def save_pending(self, session_id: str, pending: PendingInteraction) -> None:
        payload = encode_record(self.codec, pending)
        async with self._db.connection() as conn:
            await conn.execute(
                "INSERT INTO chrysa_pending_interactions "
                "(session_id, interaction_id, created_at, payload) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT (session_id, interaction_id) DO UPDATE SET "
                "created_at = excluded.created_at, payload = excluded.payload",
                (session_id, pending.interaction_id, pending.created_at, payload),
            )

    async def get_pending(
        self, session_id: str, interaction_id: str
    ) -> PendingInteraction | None:
        async with self._db.connection() as conn:
            row = await conn.fetchone(
                "SELECT payload FROM chrysa_pending_interactions "
                "WHERE session_id = ? AND interaction_id = ?",
                (session_id, interaction_id),
            )
        return self._pending(row) if row is not None else None

    async def list_pending(self, session_id: str) -> list[PendingInteraction]:
        async with self._db.connection() as conn:
            rows = await conn.fetchall(
                "SELECT payload FROM chrysa_pending_interactions "
                f"WHERE session_id = ? {_PENDING_ORDER}",
                (session_id,),
            )
        return [self._pending(row) for row in rows]

    async def clear_pending(
        self, session_id: str, interaction_id: str | None = None
    ) -> bool:
        sql = "DELETE FROM chrysa_pending_interactions WHERE session_id = ?"
        params: tuple[str, ...] = (session_id,)
        if interaction_id is not None:
            sql += " AND interaction_id = ?"
            params = (session_id, interaction_id)
        async with self._db.connection() as conn:
            deleted = await conn.execute(sql, params)
        return deleted > 0


async def _refresh_message_count(
    conn: SqlConnection, session_id: str, updated_at: float
) -> None:
    await conn.execute(
        "UPDATE chrysa_sessions SET updated_at = ?, message_count = "
        "(SELECT COUNT(*) FROM chrysa_messages WHERE session_id = ?) "
        "WHERE session_id = ?",
        (updated_at, session_id, session_id),
    )


def _encode_namespace(namespace: tuple[str, ...]) -> str:
    return json.dumps(list(namespace), ensure_ascii=False, separators=(",", ":"))


def _escape_like(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SqlKVStore(BaseKVStore):
    def __init__(
        self,
        backend: SqlBackend,
        schema: TableSchema,
        *,
        codec: PayloadCodec | None = None,
    ) -> None:
        super().__init__(codec)
        self._db = backend
        self._schemas = (schema,)

    async def setup(self) -> None:
        await self._db.open(self._schemas)

    async def aclose(self) -> None:
        await self._db.close()

    async def get(self, namespace: tuple[str, ...], key: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await conn.fetchone(
                "SELECT value FROM chrysa_kv WHERE namespace = ? AND key = ?",
                (_encode_namespace(namespace), key),
            )
        return self.codec.decode(bytes(row[0])) if row is not None else None

    async def put(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None:
        raw = self.codec.encode(value)
        async with self._db.connection() as conn:
            await conn.execute(
                "INSERT INTO chrysa_kv (namespace, key, value, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT (namespace, key) DO UPDATE SET "
                "value = excluded.value, updated_at = excluded.updated_at",
                (_encode_namespace(namespace), key, raw, time.time()),
            )

    async def delete(self, namespace: tuple[str, ...], key: str) -> bool:
        async with self._db.connection() as conn:
            deleted = await conn.execute(
                "DELETE FROM chrysa_kv WHERE namespace = ? AND key = ?",
                (_encode_namespace(namespace), key),
            )
        return deleted > 0

    async def list_keys(
        self, namespace: tuple[str, ...], *, prefix: str = ""
    ) -> list[str]:
        async with self._db.connection() as conn:
            rows = await conn.fetchall(
                "SELECT key FROM chrysa_kv "
                "WHERE namespace = ? AND key LIKE ? ESCAPE '\\' ORDER BY key ASC",
                (_encode_namespace(namespace), _escape_like(prefix) + "%"),
            )
        return [row[0] for row in rows]

    async def clear_namespace(self, namespace: tuple[str, ...]) -> int:
        async with self._db.connection() as conn:
            return await conn.execute(
                "DELETE FROM chrysa_kv WHERE namespace = ?",
                (_encode_namespace(namespace),),
            )
