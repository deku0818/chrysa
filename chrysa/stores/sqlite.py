from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chrysa.stores._sql import (
    Row,
    SqlBackend,
    SqlConnection,
    SqlKVStore,
    SqlSessionStore,
    TableSchema,
    kv_schema,
    session_schemas,
)
from chrysa.stores.codec import PayloadCodec
from chrysa.stores.lock import SessionLock

if TYPE_CHECKING:
    import aiosqlite

SQLITE_SESSION_SCHEMAS = session_schemas(real="REAL", blob="BLOB")
SQLITE_KV_SCHEMA = kv_schema(real="REAL", blob="BLOB")


class _SqliteConnection(SqlConnection):
    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        async with self._conn.execute(sql, params) as cur:
            return cur.rowcount

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None:
        async with self._conn.execute(sql, params) as cur:
            return await cur.fetchone()

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        async with self._conn.execute(sql, params) as cur:
            return list(await cur.fetchall())


class _SqliteBackend(SqlBackend):
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self, schemas: Sequence[TableSchema]) -> None:
        async with self._lock:
            if self._conn is not None:
                return
            try:
                import aiosqlite
            except ImportError as exc:
                raise ImportError(
                    "Sqlite stores require aiosqlite: install 'chrysa[sqlite]'"
                ) from exc
            in_memory = self._db_path == ":memory:"
            if not in_memory:
                await asyncio.to_thread(
                    Path(self._db_path).parent.mkdir, parents=True, exist_ok=True
                )
            conn = await aiosqlite.connect(self._db_path, isolation_level=None)
            try:
                await conn.execute("PRAGMA foreign_keys = ON")
                await conn.execute("PRAGMA busy_timeout = 5000")
                if not in_memory:
                    await conn.execute("PRAGMA journal_mode = WAL")
                for schema in schemas:
                    for statement in schema.statements:
                        await conn.execute(statement)
            except BaseException:
                await conn.close()
                raise
            self._conn = conn

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[SqlConnection]:
        async with self._lock:
            if self._conn is None:
                raise RuntimeError("SQLite store is not initialized; call setup()")
            yield _SqliteConnection(self._conn)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[SqlConnection]:
        async with self._lock:
            if self._conn is None:
                raise RuntimeError("SQLite store is not initialized; call setup()")
            await self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield _SqliteConnection(self._conn)
            except BaseException:
                await self._conn.execute("ROLLBACK")
                raise
            await self._conn.execute("COMMIT")


class SqliteSessionStore(SqlSessionStore):
    def __init__(
        self,
        db_path: str | Path,
        *,
        codec: PayloadCodec | None = None,
        session_lock: SessionLock | None = None,
    ) -> None:
        super().__init__(
            _SqliteBackend(str(db_path)),
            SQLITE_SESSION_SCHEMAS,
            codec=codec,
            session_lock=session_lock,
        )


class SqliteKVStore(SqlKVStore):
    def __init__(
        self, db_path: str | Path, *, codec: PayloadCodec | None = None
    ) -> None:
        super().__init__(_SqliteBackend(str(db_path)), SQLITE_KV_SCHEMA, codec=codec)
