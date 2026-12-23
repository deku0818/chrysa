from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, TypeAlias, TypeVar

from chrysa.stores._projection import (
    ALL_SEARCH_SCOPES,
    ProjectedMessage,
    SearchHit,
    SearchScope,
    build_snippet,
    compile_literal_pattern,
    needs_initial_turn_seq,
    normalize_search_args,
    project_messages,
)
from chrysa.stores.base import (
    BaseKVStore,
    BaseSessionStore,
    CompactionRecord,
    SessionRecord,
    StoredMessage,
    decode_record,
    encode_record,
)
from chrysa.stores.codec import JsonCodec, PayloadCodec
from chrysa.stores.lock import SessionLock
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message

Row: TypeAlias = tuple[Any, ...]
T = TypeVar("T")

_PLAIN_JSON = JsonCodec()
_SESSION_COLUMNS = (
    "session_id, workspace, created_at, updated_at, message_count, "
    "title_text, title_blob, meta"
)
_INDEX_COLUMNS = (
    "seq, turn_seq, kind, created_at, media_flags, content_text, content_blob"
)
_PENDING_ORDER = "ORDER BY created_at ASC, interaction_id ASC"
_SEARCH_COLS = (
    "session_id, session_title, workspace, scope, seq, turn_seq, created_at, body"
)
_SEARCH_SESSION_SELECT = (
    "SELECT s.updated_at AS session_updated, s.session_id AS session_id, "
    "COALESCE(s.title_text, '') AS session_title, s.workspace AS workspace, "
)


@dataclass(frozen=True)
class TableSchema:
    name: str
    statements: tuple[str, ...]


class SqlConnection(ABC):
    """Dialect primitives over one active connection; SQL uses ``?`` placeholders."""

    @abstractmethod
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int: ...

    @abstractmethod
    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None: ...

    @abstractmethod
    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Row]: ...

    async def apply_schemas(self, schemas: Sequence[TableSchema]) -> None:
        for schema in schemas:
            for statement in schema.statements:
                await self.execute(statement)


class SqlBackend(ABC):
    """Connection and transaction lifecycle strategy for a SQL dialect."""

    @abstractmethod
    async def open(self, schemas: Sequence[TableSchema]) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    def connection(self) -> AbstractAsyncContextManager[SqlConnection]: ...

    @abstractmethod
    def transaction(self) -> AbstractAsyncContextManager[SqlConnection]: ...

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        async with self.connection() as conn:
            return await conn.execute(sql, params)

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None:
        async with self.connection() as conn:
            return await conn.fetchone(sql, params)

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        async with self.connection() as conn:
            return await conn.fetchall(sql, params)


class SqlSessionStore(BaseSessionStore):
    def __init__(
        self,
        backend: SqlBackend,
        schemas: Sequence[TableSchema],
        *,
        codec: PayloadCodec | None = None,
        session_lock: SessionLock | None = None,
        like_op: str = "LIKE",
        fts_table: str | None = None,
    ) -> None:
        super().__init__(codec, session_lock=session_lock)
        self._db = backend
        self._schemas = tuple(schemas)
        self._like_op = like_op
        self._fts_table = fts_table
        self._is_plaintext = type(self.codec) is JsonCodec

    async def setup(self) -> None:
        await self._db.open(self._schemas)

    async def aclose(self) -> None:
        await self._db.close()

    async def get_session(self, session_id: str) -> SessionRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_SESSION_COLUMNS} FROM chrysa_sessions WHERE session_id = ?",
            (session_id,),
        )
        return self._decode_session(row) if row is not None else None

    async def upsert_session(self, record: SessionRecord) -> None:
        title_text, title_blob = self._encode_title(record.title)
        meta = self.codec.encode(record.meta)
        await self._db.execute(
            f"INSERT INTO chrysa_sessions ({_SESSION_COLUMNS}) "
            "VALUES (?, ?, ?, ?, "
            "(SELECT COUNT(*) FROM chrysa_messages WHERE session_id = ?), ?, ?, ?) "
            "ON CONFLICT (session_id) DO UPDATE SET "
            "workspace = excluded.workspace, updated_at = excluded.updated_at, "
            "message_count = excluded.message_count, title_text = excluded.title_text, "
            "title_blob = excluded.title_blob, meta = excluded.meta",
            (
                record.session_id,
                record.workspace,
                record.created_at,
                record.updated_at,
                record.session_id,
                title_text,
                title_blob,
                meta,
            ),
        )

    async def list_sessions(
        self, *, workspace: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SessionRecord]:
        where, params = (
            ("", ()) if workspace is None else ("WHERE workspace = ? ", (workspace,))
        )
        rows = await self._db.fetchall(
            f"SELECT {_SESSION_COLUMNS} FROM chrysa_sessions {where}"
            "ORDER BY updated_at DESC, session_id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return [self._decode_session(row) for row in rows]

    async def delete_session(self, session_id: str) -> bool:
        deleted = await self._db.execute(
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
        payloads = [encode_record(self.codec, msg) for msg in messages]
        title_text, title_blob = self._encode_title("")
        empty_meta = self.codec.encode({})
        async with self._db.transaction() as conn:
            await conn.execute(
                f"INSERT INTO chrysa_sessions ({_SESSION_COLUMNS}) "
                "VALUES (?, ?, ?, ?, 0, ?, ?, ?) ON CONFLICT (session_id) DO UPDATE SET "
                "workspace = COALESCE(?, chrysa_sessions.workspace)",
                (
                    session_id,
                    workspace or "",
                    now,
                    now,
                    title_text,
                    title_blob,
                    empty_meta,
                    workspace,
                ),
            )
            max_row = await conn.fetchone(
                "SELECT COALESCE(MAX(seq), 0) FROM chrysa_messages WHERE session_id = ?",
                (session_id,),
            )
            assert max_row is not None
            first_seq = max_row[0] + 1
            for offset, payload in enumerate(payloads):
                await conn.execute(
                    "INSERT INTO chrysa_messages (session_id, seq, created_at, payload) "
                    "VALUES (?, ?, ?, ?)",
                    (session_id, first_seq + offset, now, payload),
                )
            stored = [
                StoredMessage(seq=first_seq + i, message=msg, created_at=now)
                for i, msg in enumerate(messages)
            ]
            await self._insert_projected_entries(conn, session_id, stored)
            await _refresh_message_count(conn, session_id, now)
        return stored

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
        return [
            self._decode_message(row) for row in await self._db.fetchall(sql, params)
        ]

    async def delete_messages_after(self, session_id: str, seq: int) -> int:
        async with self._db.transaction() as conn:
            deleted = await conn.execute(
                "DELETE FROM chrysa_messages WHERE session_id = ? AND seq > ?",
                (session_id, seq),
            )
            if deleted:
                await conn.execute(
                    "DELETE FROM chrysa_message_index WHERE session_id = ? AND seq > ?",
                    (session_id, seq),
                )
                await _refresh_message_count(conn, session_id, time.time())
        return deleted

    async def save_compaction(
        self, session_id: str, compaction: CompactionRecord
    ) -> None:
        await self._db.execute(
            "INSERT INTO chrysa_compactions "
            "(id, session_id, up_to_seq, created_at, payload) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET "
            "up_to_seq = excluded.up_to_seq, payload = excluded.payload",
            (
                compaction.id,
                session_id,
                compaction.up_to_seq,
                compaction.created_at,
                encode_record(self.codec, compaction),
            ),
        )

    async def get_latest_compaction(self, session_id: str) -> CompactionRecord | None:
        row = await self._db.fetchone(
            "SELECT payload FROM chrysa_compactions WHERE session_id = ? "
            "ORDER BY up_to_seq DESC, created_at DESC LIMIT 1",
            (session_id,),
        )
        return self._decode_payload(CompactionRecord, row) if row is not None else None

    async def list_compactions(self, session_id: str) -> list[CompactionRecord]:
        rows = await self._db.fetchall(
            "SELECT payload FROM chrysa_compactions WHERE session_id = ? "
            "ORDER BY up_to_seq ASC, created_at ASC",
            (session_id,),
        )
        return [self._decode_payload(CompactionRecord, row) for row in rows]

    async def delete_compactions_after(self, session_id: str, seq: int) -> int:
        return await self._db.execute(
            "DELETE FROM chrysa_compactions WHERE session_id = ? AND up_to_seq > ?",
            (session_id, seq),
        )

    async def save_pending(self, session_id: str, pending: PendingInteraction) -> None:
        await self._db.execute(
            "INSERT INTO chrysa_pending_interactions "
            "(session_id, interaction_id, created_at, payload) "
            "VALUES (?, ?, ?, ?) ON CONFLICT (session_id, interaction_id) DO UPDATE SET "
            "created_at = excluded.created_at, payload = excluded.payload",
            (
                session_id,
                pending.interaction_id,
                pending.created_at,
                encode_record(self.codec, pending),
            ),
        )

    async def get_pending(
        self, session_id: str, interaction_id: str
    ) -> PendingInteraction | None:
        row = await self._db.fetchone(
            "SELECT payload FROM chrysa_pending_interactions "
            "WHERE session_id = ? AND interaction_id = ?",
            (session_id, interaction_id),
        )
        return (
            self._decode_payload(PendingInteraction, row) if row is not None else None
        )

    async def list_pending(self, session_id: str) -> list[PendingInteraction]:
        rows = await self._db.fetchall(
            "SELECT payload FROM chrysa_pending_interactions "
            f"WHERE session_id = ? {_PENDING_ORDER}",
            (session_id,),
        )
        return [self._decode_payload(PendingInteraction, row) for row in rows]

    async def clear_pending(
        self, session_id: str, interaction_id: str | None = None
    ) -> bool:
        sql = "DELETE FROM chrysa_pending_interactions WHERE session_id = ?"
        params: tuple[str, ...] = (session_id,)
        if interaction_id is not None:
            sql += " AND interaction_id = ?"
            params = (session_id, interaction_id)
        return (await self._db.execute(sql, params)) > 0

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
        can_pushdown = (
            self._is_plaintext
            and "\x00" not in needle
            and (self._like_op == "ILIKE" or _is_ascii_or_caseless(needle))
        )
        if not can_pushdown:
            return await super().search(
                query,
                scopes=scope_set,
                workspace=workspace,
                session_id=session_id,
                per_session_limit=per_session_limit,
                snippet_chars=snippet_chars,
                limit=limit,
                offset=offset,
            )
        return await self._search_sql(
            needle,
            compile_literal_pattern(needle),
            scope_set,
            workspace,
            session_id,
            per_session_limit,
            snippet_chars,
            limit,
            offset,
        )

    async def _load_projected(
        self, session_id: str
    ) -> tuple[int, list[ProjectedMessage]]:
        async with self._db.connection() as conn:
            max_row = await conn.fetchone(
                "SELECT COALESCE(MAX(seq), 0) FROM chrysa_messages WHERE session_id = ?",
                (session_id,),
            )
            max_seq = int(max_row[0]) if max_row is not None else 0
            if max_seq == 0:
                return 0, []
            rows = await conn.fetchall(
                f"SELECT {_INDEX_COLUMNS} FROM chrysa_message_index "
                "WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            )
        return max_seq, [self._decode_index_entry(row) for row in rows]

    async def _insert_projected_entries(
        self, conn: SqlConnection, session_id: str, stored: Sequence[StoredMessage]
    ) -> None:
        initial_turn_seq: int | None = None
        if needs_initial_turn_seq(stored):
            turn_row = await conn.fetchone(
                "SELECT MAX(seq) FROM chrysa_message_index "
                "WHERE session_id = ? AND kind = 'input'",
                (session_id,),
            )
            initial_turn_seq = turn_row[0] if turn_row is not None else None
        for entry in project_messages(stored, initial_turn_seq):
            flags, content_text, content_blob = self._encode_index_entry(entry)
            await conn.execute(
                "INSERT INTO chrysa_message_index ("
                "session_id, seq, turn_seq, kind, created_at, "
                "media_flags, content_text, content_blob"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    entry.seq,
                    entry.turn_seq,
                    entry.kind,
                    entry.created_at,
                    flags,
                    content_text,
                    content_blob,
                ),
            )

    async def _search_sql(
        self,
        needle: str,
        pattern: re.Pattern[str],
        scopes: frozenset[SearchScope],
        workspace: str | None,
        session_id: str | None,
        per_session_limit: int | None,
        snippet_chars: int,
        limit: int,
        offset: int,
    ) -> list[SearchHit]:
        like_param = f"%{_escape_like(needle)}%"
        filter_sql = (" AND s.session_id = ?" if session_id is not None else "") + (
            " AND s.workspace = ?" if workspace is not None else ""
        )
        filter_args = tuple(v for v in (session_id, workspace) if v is not None)

        branches: list[tuple[str, list[Any]]] = []
        if "title" in scopes:
            branches.append(
                self._title_search_branch(like_param, filter_sql, filter_args)
            )
        if msg_scopes := sorted(scopes & {"input", "output"}):
            branches.append(
                self._message_search_branch(
                    needle, like_param, msg_scopes, filter_sql, filter_args
                )
            )

        union_sql = " UNION ALL ".join(sql for sql, _ in branches)
        params = [arg for _, branch_args in branches for arg in branch_args]
        order = (
            "ORDER BY session_updated DESC, session_id DESC, priority ASC, seq DESC "
            "LIMIT ? OFFSET ?"
        )
        if per_session_limit is not None and bool(scopes & {"input", "output"}):
            full_sql = (
                f"WITH raw_hits AS ({union_sql}), ranked AS ("
                f"SELECT {_SEARCH_COLS}, session_updated, priority, "
                "ROW_NUMBER() OVER ("
                "PARTITION BY session_id ORDER BY priority ASC, seq DESC"
                ") AS row_num "
                f"FROM raw_hits) SELECT {_SEARCH_COLS} FROM ranked "
                f"WHERE row_num <= ? {order}"
            )
            params.extend([per_session_limit, limit, offset])
        else:
            full_sql = (
                f"WITH raw_hits AS ({union_sql}) "
                f"SELECT {_SEARCH_COLS} FROM raw_hits {order}"
            )
            params.extend([limit, offset])

        rows = await self._db.fetchall(full_sql, params)
        return [
            SearchHit(
                session_id=hit_session_id,
                scope=scope,
                snippet=snippet,
                session_title=str(session_title),
                workspace=str(hit_workspace),
                seq=seq,
                turn_seq=turn_seq,
                created_at=created_at,
            )
            for (
                hit_session_id,
                session_title,
                hit_workspace,
                scope,
                seq,
                turn_seq,
                created_at,
                body,
            ) in rows
            if (snippet := build_snippet(str(body), pattern, snippet_chars)) is not None
        ]

    def _title_search_branch(
        self, like_param: str, filter_sql: str, filter_args: tuple[Any, ...]
    ) -> tuple[str, list[Any]]:
        sql = (
            f"{_SEARCH_SESSION_SELECT}0 AS priority, CAST(NULL AS INTEGER) AS seq, "
            "CAST(NULL AS INTEGER) AS turn_seq, CAST('title' AS TEXT) AS scope, "
            "s.updated_at AS created_at, s.title_text AS body FROM chrysa_sessions s "
            f"WHERE s.title_text {self._like_op} ? ESCAPE '\\'{filter_sql}"
        )
        return sql, [like_param, *filter_args]

    def _message_search_branch(
        self,
        needle: str,
        like_param: str,
        msg_scopes: Sequence[str],
        filter_sql: str,
        filter_args: tuple[Any, ...],
    ) -> tuple[str, list[Any]]:
        placeholders = ", ".join("?" for _ in msg_scopes)
        select_cols = (
            f"{_SEARCH_SESSION_SELECT}1 AS priority, m.seq AS seq, "
            "m.turn_seq AS turn_seq, m.kind AS scope, "
            "m.created_at AS created_at, m.content_text AS body "
        )
        if self._fts_table is not None and len(needle) >= 3:
            fts_query = '"' + needle.replace('"', '""') + '"'
            source = (
                f"FROM {self._fts_table} f "
                "JOIN chrysa_message_index m ON m.rowid = f.rowid "
                "JOIN chrysa_sessions s ON s.session_id = m.session_id "
                f"WHERE {self._fts_table} MATCH ? "
                f"AND m.content_text {self._like_op} ? ESCAPE '\\' "
            )
            args = [fts_query, like_param, *msg_scopes, *filter_args]
        else:
            source = (
                "FROM chrysa_message_index m "
                "JOIN chrysa_sessions s ON s.session_id = m.session_id "
                f"WHERE m.content_text {self._like_op} ? ESCAPE '\\' "
            )
            args = [like_param, *msg_scopes, *filter_args]
        return f"{select_cols}{source}AND m.kind IN ({placeholders}){filter_sql}", args

    def _encode_title(self, title: str) -> tuple[str | None, bytes | None]:
        if self._is_plaintext:
            return title, None
        return None, self.codec.encode({"title": title})

    def _decode_title(self, title_text: str | None, title_blob: Any) -> str:
        data = (
            self.codec.decode(bytes(title_blob))
            if title_blob is not None
            else self._decode_plain_fallback({"title": title_text or ""})
        )
        return str(data["title"])

    def _encode_index_entry(
        self, entry: ProjectedMessage
    ) -> tuple[int, str | None, bytes | None]:
        if self._is_plaintext:
            flags = (1 if entry.has_image else 0) | (2 if entry.has_document else 0)
            return flags, entry.text, None
        return (
            0,
            None,
            self.codec.encode(
                {
                    "text": entry.text,
                    "has_image": entry.has_image,
                    "has_document": entry.has_document,
                }
            ),
        )

    def _decode_index_entry(self, row: Row) -> ProjectedMessage:
        seq, turn_seq, kind, created_at, media_flags, content_text, content_blob = row
        data = (
            self.codec.decode(bytes(content_blob))
            if content_blob is not None
            else self._decode_plain_fallback(
                {
                    "text": content_text or "",
                    "has_image": bool(media_flags & 1),
                    "has_document": bool(media_flags & 2),
                }
            )
        )
        return ProjectedMessage(
            seq=seq,
            turn_seq=turn_seq,
            kind=kind,
            created_at=created_at,
            text=str(data["text"]),
            has_image=bool(data.get("has_image", False)),
            has_document=bool(data.get("has_document", False)),
        )

    def _decode_plain_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._is_plaintext:
            return payload
        return self.codec.decode(_PLAIN_JSON.encode(payload))

    def _decode_session(self, row: Row) -> SessionRecord:
        sid, ws, created_at, updated_at, count, title_text, title_blob, meta = row
        return SessionRecord(
            session_id=sid,
            title=self._decode_title(title_text, title_blob),
            workspace=ws,
            created_at=created_at,
            updated_at=updated_at,
            message_count=count,
            meta=self.codec.decode(bytes(meta)),
        )

    def _decode_message(self, row: Row) -> StoredMessage:
        seq, created_at, payload = row
        return StoredMessage(
            seq=seq,
            message=decode_record(self.codec, Message, bytes(payload)),
            created_at=created_at,
        )

    def _decode_payload(self, tp: type[T], row: Row) -> T:
        return decode_record(self.codec, tp, bytes(row[0]))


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
        row = await self._db.fetchone(
            "SELECT value FROM chrysa_kv WHERE namespace = ? AND key = ?",
            (_encode_namespace(namespace), key),
        )
        return self.codec.decode(bytes(row[0])) if row is not None else None

    async def put(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None:
        await self._db.execute(
            "INSERT INTO chrysa_kv (namespace, key, value, updated_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT (namespace, key) DO UPDATE SET "
            "value = excluded.value, updated_at = excluded.updated_at",
            (_encode_namespace(namespace), key, self.codec.encode(value), time.time()),
        )

    async def delete(self, namespace: tuple[str, ...], key: str) -> bool:
        deleted = await self._db.execute(
            "DELETE FROM chrysa_kv WHERE namespace = ? AND key = ?",
            (_encode_namespace(namespace), key),
        )
        return deleted > 0

    async def list_keys(
        self, namespace: tuple[str, ...], *, prefix: str = ""
    ) -> list[str]:
        rows = await self._db.fetchall(
            "SELECT key FROM chrysa_kv "
            "WHERE namespace = ? AND key LIKE ? ESCAPE '\\' ORDER BY key ASC",
            (_encode_namespace(namespace), _escape_like(prefix) + "%"),
        )
        return [row[0] for row in rows]

    async def clear_namespace(self, namespace: tuple[str, ...]) -> int:
        return await self._db.execute(
            "DELETE FROM chrysa_kv WHERE namespace = ?",
            (_encode_namespace(namespace),),
        )


def session_schemas(
    *, real: str, blob: str, sqlite_fts: bool = False
) -> tuple[TableSchema, ...]:
    fts = (
        (
            TableSchema(
                "chrysa_message_fts",
                (
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chrysa_message_fts USING fts5("
                    "content_text, content='chrysa_message_index', "
                    "content_rowid='rowid', tokenize='trigram')",
                    "CREATE TRIGGER IF NOT EXISTS trg_chrysa_message_index_ai "
                    "AFTER INSERT ON chrysa_message_index "
                    "WHEN NEW.content_text IS NOT NULL BEGIN "
                    "INSERT INTO chrysa_message_fts(rowid, content_text) "
                    "VALUES (NEW.rowid, NEW.content_text); END",
                    "CREATE TRIGGER IF NOT EXISTS trg_chrysa_message_index_ad "
                    "AFTER DELETE ON chrysa_message_index "
                    "WHEN OLD.content_text IS NOT NULL BEGIN "
                    "INSERT INTO chrysa_message_fts(chrysa_message_fts, rowid, content_text) "
                    "VALUES ('delete', OLD.rowid, OLD.content_text); END",
                    "CREATE TRIGGER IF NOT EXISTS trg_chrysa_message_index_au "
                    "AFTER UPDATE ON chrysa_message_index BEGIN "
                    "INSERT INTO chrysa_message_fts(chrysa_message_fts, rowid, content_text) "
                    "SELECT 'delete', OLD.rowid, OLD.content_text "
                    "WHERE OLD.content_text IS NOT NULL; "
                    "INSERT INTO chrysa_message_fts(rowid, content_text) "
                    "SELECT NEW.rowid, NEW.content_text "
                    "WHERE NEW.content_text IS NOT NULL; END",
                ),
            ),
        )
        if sqlite_fts
        else ()
    )
    return (
        TableSchema(
            "chrysa_sessions",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_sessions ("
                "session_id TEXT PRIMARY KEY, workspace TEXT NOT NULL DEFAULT '', "
                f"created_at {real} NOT NULL, updated_at {real} NOT NULL, "
                "message_count INTEGER NOT NULL DEFAULT 0, title_text TEXT, "
                f"title_blob {blob}, meta {blob} NOT NULL)",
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
                f"seq INTEGER NOT NULL, created_at {real} NOT NULL, "
                f"payload {blob} NOT NULL, PRIMARY KEY (session_id, seq))",
            ),
        ),
        TableSchema(
            "chrysa_message_index",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_message_index ("
                "session_id TEXT NOT NULL "
                "REFERENCES chrysa_sessions(session_id) ON DELETE CASCADE, "
                "seq INTEGER NOT NULL, turn_seq INTEGER, kind TEXT NOT NULL, "
                f"created_at {real} NOT NULL, media_flags INTEGER NOT NULL DEFAULT 0, "
                f"content_text TEXT, content_blob {blob}, PRIMARY KEY (session_id, seq))",
                "CREATE INDEX IF NOT EXISTS idx_chrysa_message_index_session_kind_seq "
                "ON chrysa_message_index (session_id, kind, seq DESC)",
            ),
        ),
        *fts,
        TableSchema(
            "chrysa_compactions",
            (
                "CREATE TABLE IF NOT EXISTS chrysa_compactions ("
                "id TEXT PRIMARY KEY, session_id TEXT NOT NULL "
                "REFERENCES chrysa_sessions(session_id) ON DELETE CASCADE, "
                f"up_to_seq INTEGER NOT NULL, created_at {real} NOT NULL, "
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
                f"interaction_id TEXT NOT NULL, created_at {real} NOT NULL, "
                f"payload {blob} NOT NULL, PRIMARY KEY (session_id, interaction_id))",
            ),
        ),
    )


def kv_schema(*, real: str, blob: str) -> TableSchema:
    return TableSchema(
        "chrysa_kv",
        (
            "CREATE TABLE IF NOT EXISTS chrysa_kv ("
            "namespace TEXT NOT NULL, key TEXT NOT NULL, "
            f"value {blob} NOT NULL, updated_at {real} NOT NULL, "
            "PRIMARY KEY (namespace, key))",
        ),
    )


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


def _is_ascii_or_caseless(text: str) -> bool:
    return all(
        ord(ch) < 128 or ch.upper() == ch.lower() == ch.casefold() for ch in text
    )
