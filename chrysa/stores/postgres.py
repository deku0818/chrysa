from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from functools import cache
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
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

POSTGRES_SESSION_SCHEMAS = session_schemas(real="DOUBLE PRECISION", blob="BYTEA")
POSTGRES_KV_SCHEMA = kv_schema(real="DOUBLE PRECISION", blob="BYTEA")


@cache
def _pg_sql(sql: str) -> str:
    return sql.replace("%", "%%").replace("?", "%s")


class _PostgresConnection(SqlConnection):
    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        async with self._conn.cursor() as cur:
            await cur.execute(_pg_sql(sql), params)
            return cur.rowcount

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None:
        async with self._conn.cursor() as cur:
            await cur.execute(_pg_sql(sql), params)
            return await cur.fetchone()

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        async with self._conn.cursor() as cur:
            await cur.execute(_pg_sql(sql), params)
            return await cur.fetchall()


@asynccontextmanager
async def _yield_connection(
    raw: AsyncConnection[Any], *, transactional: bool
) -> AsyncIterator[SqlConnection]:
    if transactional or not raw.autocommit:
        async with raw.transaction():
            yield _PostgresConnection(raw)
    else:
        yield _PostgresConnection(raw)


class _PostgresPoolBackend(SqlBackend):
    """Uses an owned or borrowed psycopg AsyncConnectionPool for concurrent access."""

    def __init__(
        self,
        target: str | AsyncConnectionPool[Any],
        *,
        min_size: int = 1,
        max_size: int = 10,
    ) -> None:
        self._dsn: str | None = target if isinstance(target, str) else None
        self._pool: AsyncConnectionPool[Any] | None = (
            None if isinstance(target, str) else target
        )
        self._owned = isinstance(target, str)
        self._min_size = min_size
        self._max_size = max_size
        self._opened = False
        self._setup_lock = asyncio.Lock()

    async def open(self, schemas: Sequence[TableSchema]) -> None:
        async with self._setup_lock:
            if self._opened:
                return
            if self._owned:
                try:
                    from psycopg_pool import AsyncConnectionPool
                except ImportError as exc:
                    raise ImportError(
                        "Postgres stores require psycopg and psycopg-pool: "
                        "install 'chrysa[postgres]'"
                    ) from exc
                assert self._dsn is not None
                pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                    self._dsn,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    open=False,
                    kwargs={"autocommit": True, "prepare_threshold": 0},
                )
                try:
                    await pool.open(wait=True)
                except BaseException:
                    await pool.close()
                    raise
                self._pool = pool

            self._opened = True
            try:
                async with self.transaction() as conn:
                    for schema in schemas:
                        for statement in schema.statements:
                            await conn.execute(statement)
            except BaseException:
                self._opened = False
                if self._owned and self._pool is not None:
                    await self._pool.close()
                    self._pool = None
                raise

    async def close(self) -> None:
        async with self._setup_lock:
            self._opened = False
            if self._owned and self._pool is not None:
                await self._pool.close()
                self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[SqlConnection]:
        if not self._opened or self._pool is None:
            raise RuntimeError("Postgres store is not initialized; call setup()")
        async with (
            self._pool.connection() as raw,
            _yield_connection(raw, transactional=False) as conn,
        ):
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[SqlConnection]:
        if not self._opened or self._pool is None:
            raise RuntimeError("Postgres store is not initialized; call setup()")
        async with (
            self._pool.connection() as raw,
            _yield_connection(raw, transactional=True) as conn,
        ):
            yield conn


class _PostgresSingleConnBackend(SqlBackend):
    """Wraps a single borrowed AsyncConnection (autocommit True or False)."""

    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn
        self._lock = asyncio.Lock()
        self._opened = False

    async def open(self, schemas: Sequence[TableSchema]) -> None:
        async with self._lock:
            if self._opened:
                return
            async with _yield_connection(self._conn, transactional=True) as conn:
                for schema in schemas:
                    for statement in schema.statements:
                        await conn.execute(statement)
            self._opened = True

    async def close(self) -> None:
        async with self._lock:
            self._opened = False

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[SqlConnection]:
        async with self._lock:
            if not self._opened:
                raise RuntimeError("Postgres store is not initialized; call setup()")
            async with _yield_connection(self._conn, transactional=False) as conn:
                yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[SqlConnection]:
        async with self._lock:
            if not self._opened:
                raise RuntimeError("Postgres store is not initialized; call setup()")
            async with _yield_connection(self._conn, transactional=True) as conn:
                yield conn


def _make_backend(
    target: str | AsyncConnectionPool[Any] | AsyncConnection[Any],
    *,
    min_size: int,
    max_size: int,
) -> SqlBackend:
    if isinstance(target, str) or callable(getattr(target, "connection", None)):
        return _PostgresPoolBackend(target, min_size=min_size, max_size=max_size)  # type: ignore[arg-type]
    return _PostgresSingleConnBackend(target)  # type: ignore[arg-type]


class PostgresSessionStore(SqlSessionStore):
    """Backed by a DSN (owned ``AsyncConnectionPool``), a borrowed
    ``AsyncConnectionPool``, or a borrowed ``AsyncConnection``."""

    def __init__(
        self,
        target: str | AsyncConnectionPool[Any] | AsyncConnection[Any],
        *,
        min_size: int = 1,
        max_size: int = 10,
        codec: PayloadCodec | None = None,
        session_lock: SessionLock | None = None,
    ) -> None:
        super().__init__(
            _make_backend(target, min_size=min_size, max_size=max_size),
            POSTGRES_SESSION_SCHEMAS,
            codec=codec,
            session_lock=session_lock,
        )


class PostgresKVStore(SqlKVStore):
    """Backed by a DSN (owned ``AsyncConnectionPool``), a borrowed
    ``AsyncConnectionPool``, or a borrowed ``AsyncConnection``."""

    def __init__(
        self,
        target: str | AsyncConnectionPool[Any] | AsyncConnection[Any],
        *,
        min_size: int = 1,
        max_size: int = 10,
        codec: PayloadCodec | None = None,
    ) -> None:
        super().__init__(
            _make_backend(target, min_size=min_size, max_size=max_size),
            POSTGRES_KV_SCHEMA,
            codec=codec,
        )
