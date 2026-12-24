from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import cache
from typing import TYPE_CHECKING, Any

from chrysa.stores._sql import (
    Row,
    SqlBackend,
    SqlConnection,
    SqlKVStore,
    SqlSessionStore,
    kv_schema,
    session_schemas,
)
from chrysa.stores.base import TableSchema
from chrysa.stores.codec import PayloadCodec
from chrysa.stores.lock import SessionLock

if TYPE_CHECKING:
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

POSTGRES_SESSION_SCHEMAS = session_schemas(real="DOUBLE PRECISION", blob="BYTEA")
POSTGRES_KV_SCHEMA = kv_schema(real="DOUBLE PRECISION", blob="BYTEA")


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
            _PostgresBackend(target, min_size=min_size, max_size=max_size),
            POSTGRES_SESSION_SCHEMAS,
            codec=codec,
            session_lock=session_lock,
            like_op="ILIKE",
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
            _PostgresBackend(target, min_size=min_size, max_size=max_size),
            POSTGRES_KV_SCHEMA,
            codec=codec,
        )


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


class _PostgresBackend(SqlBackend):
    def __init__(
        self,
        target: str | AsyncConnectionPool[Any] | AsyncConnection[Any],
        *,
        min_size: int = 1,
        max_size: int = 10,
    ) -> None:
        is_pool = callable(getattr(target, "connection", None))
        self._dsn: str | None = target if isinstance(target, str) else None
        self._pool: AsyncConnectionPool[Any] | None = (
            target if is_pool else None  # type: ignore[assignment]
        )
        self._conn: AsyncConnection[Any] | None = (
            None if isinstance(target, str) or is_pool else target  # type: ignore[assignment]
        )
        self._min_size = min_size
        self._max_size = max_size
        self._opened = False
        self._setup_lock = asyncio.Lock()
        self._conn_lock = asyncio.Lock()

    async def open(self, schemas: Sequence[TableSchema]) -> None:
        async with self._setup_lock:
            if self._opened:
                return
            if self._dsn is not None:
                self._pool = await _open_owned_pool(
                    self._dsn, self._min_size, self._max_size
                )
            self._opened = True
            try:
                async with self.transaction() as conn:
                    await conn.apply_schemas(schemas)
            except BaseException:
                await self._teardown()
                raise

    async def close(self) -> None:
        async with self._setup_lock:
            await self._teardown()

    def connection(self) -> AbstractAsyncContextManager[SqlConnection]:
        return self._borrow(transactional=False)

    def transaction(self) -> AbstractAsyncContextManager[SqlConnection]:
        return self._borrow(transactional=True)

    async def _teardown(self) -> None:
        if self._conn is not None:
            async with self._conn_lock:
                self._opened = False
            return
        self._opened = False
        if self._dsn is not None and self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def _borrow(self, *, transactional: bool) -> AsyncIterator[SqlConnection]:
        if self._conn is not None:
            async with self._conn_lock:
                if not self._opened:
                    raise RuntimeError(
                        "Postgres store is not initialized; call setup()"
                    )
                async with _yield_connection(
                    self._conn, transactional=transactional
                ) as conn:
                    yield conn
            return
        if not self._opened or self._pool is None:
            raise RuntimeError("Postgres store is not initialized; call setup()")
        async with (
            self._pool.connection() as raw,
            _yield_connection(raw, transactional=transactional) as conn,
        ):
            yield conn


async def _open_owned_pool(
    dsn: str, min_size: int, max_size: int
) -> AsyncConnectionPool[Any]:
    try:
        from psycopg_pool import AsyncConnectionPool
    except ImportError as exc:
        raise ImportError(
            "Postgres stores require psycopg and psycopg-pool: "
            "install 'chrysa[postgres]'"
        ) from exc
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    try:
        await pool.open(wait=True)
    except BaseException:
        await pool.close()
        raise
    return pool


@cache
def _pg_sql(sql: str) -> str:
    return sql.replace("%", "%%").replace("?", "%s")


@asynccontextmanager
async def _yield_connection(
    raw: AsyncConnection[Any], *, transactional: bool
) -> AsyncIterator[SqlConnection]:
    if transactional or not raw.autocommit:
        async with raw.transaction():
            yield _PostgresConnection(raw)
    else:
        yield _PostgresConnection(raw)
