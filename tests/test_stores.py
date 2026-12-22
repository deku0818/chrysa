from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from chrysa.stores import (
    AesCodec,
    BaseKVStore,
    BaseSessionStore,
    CompactionRecord,
    FileKVStore,
    FileSessionStore,
    InMemoryKVStore,
    InMemorySessionStore,
    InProcessSessionLock,
    JsonCodec,
    PostgresKVStore,
    PostgresSessionStore,
    SessionBusyError,
    SqliteKVStore,
    SqliteSessionStore,
)
from chrysa.testing import KVStoreContract, SessionStoreContract
from chrysa.types import Usage, UserMessage, text_content

_AES_KEY = b"0123456789abcdef"


class TestInMemorySessionStore(SessionStoreContract):
    @pytest.fixture
    async def session_store(self) -> AsyncIterator[BaseSessionStore]:
        async with InMemorySessionStore() as store:
            yield store


class TestFileSessionStore(SessionStoreContract):
    @pytest.fixture
    async def session_store(self, tmp_path: Path) -> AsyncIterator[BaseSessionStore]:
        async with FileSessionStore(tmp_path / "sessions") as store:
            yield store


class TestSqliteSessionStore(SessionStoreContract):
    @pytest.fixture
    async def session_store(self, tmp_path: Path) -> AsyncIterator[BaseSessionStore]:
        async with SqliteSessionStore(tmp_path / "sessions.db") as store:
            yield store


class TestInMemoryKVStore(KVStoreContract):
    @pytest.fixture
    async def kv_store(self) -> AsyncIterator[BaseKVStore]:
        async with InMemoryKVStore() as store:
            yield store


class TestFileKVStore(KVStoreContract):
    @pytest.fixture
    async def kv_store(self, tmp_path: Path) -> AsyncIterator[BaseKVStore]:
        async with FileKVStore(tmp_path / "kv") as store:
            yield store


class TestSqliteKVStore(KVStoreContract):
    @pytest.fixture
    async def kv_store(self, tmp_path: Path) -> AsyncIterator[BaseKVStore]:
        async with SqliteKVStore(tmp_path / "kv.db") as store:
            yield store


_PG_DSN = os.environ.get("CHRYSA_TEST_POSTGRES_DSN")


async def _truncate_pg(dsn: str) -> None:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "TRUNCATE chrysa_pending_interactions, chrysa_compactions, "
                "chrysa_messages, chrysa_sessions RESTART IDENTITY CASCADE"
            )


async def _truncate_pg_kv(dsn: str) -> None:
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute("TRUNCATE chrysa_kv")


@pytest.mark.skipif(not _PG_DSN, reason="CHRYSA_TEST_POSTGRES_DSN not set")
class TestPostgresSessionStore(SessionStoreContract):
    @pytest.fixture
    async def session_store(self) -> AsyncIterator[BaseSessionStore]:
        assert _PG_DSN is not None
        async with PostgresSessionStore(_PG_DSN, min_size=2, max_size=6) as store:
            await _truncate_pg(_PG_DSN)
            yield store


@pytest.mark.skipif(not _PG_DSN, reason="CHRYSA_TEST_POSTGRES_DSN not set")
class TestPostgresKVStore(KVStoreContract):
    @pytest.fixture
    async def kv_store(self) -> AsyncIterator[BaseKVStore]:
        assert _PG_DSN is not None
        async with PostgresKVStore(_PG_DSN, min_size=1, max_size=4) as store:
            await _truncate_pg_kv(_PG_DSN)
            yield store


@pytest.mark.skipif(not _PG_DSN, reason="CHRYSA_TEST_POSTGRES_DSN not set")
async def test_postgres_borrowed_pool_and_non_autocommit_connection() -> None:
    import asyncio

    import psycopg
    from psycopg_pool import AsyncConnectionPool

    assert _PG_DSN is not None

    # 1. Borrowed AsyncConnectionPool (autocommit=False default) stays open after store closes.
    async with AsyncConnectionPool(_PG_DSN, min_size=2, max_size=6, open=False) as pool:
        await pool.open(wait=True)
        async with PostgresSessionStore(pool) as store:
            await _truncate_pg(_PG_DSN)
            await asyncio.gather(
                *(
                    store.append_messages(
                        f"pool-t-{i % 3}", [UserMessage.from_content(f"msg-{i}")]
                    )
                    for i in range(18)
                )
            )
            for idx in range(3):
                msgs = await store.get_messages(f"pool-t-{idx}")
                assert [m.seq for m in msgs] == [1, 2, 3, 4, 5, 6]
        # Borrowed pool must still be usable after store.aclose().
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                assert await cur.fetchone() == (1,)

    # 2. Borrowed single AsyncConnection with default autocommit=False works cleanly.
    async with await psycopg.AsyncConnection.connect(_PG_DSN) as conn:
        assert conn.autocommit is False
        async with PostgresSessionStore(conn) as store:
            await _truncate_pg(_PG_DSN)
            await store.append_messages(
                "single-conn", [UserMessage.from_content("committed")]
            )
        # Verify committed from an independent connection.
        async with PostgresSessionStore(_PG_DSN) as verifier:
            loaded = await verifier.get_messages("single-conn")
            assert [text_content(m.message) for m in loaded] == ["committed"]


async def test_file_store_human_readable_and_reopen(tmp_path: Path) -> None:
    root = tmp_path / "files"
    async with FileSessionStore(root) as store:
        await store.append_messages("chat-1", [UserMessage.from_content("hello world")])

    raw_text = (root / "chat-1" / "messages.jsonl").read_text(encoding="utf-8")
    assert "hello world" in raw_text

    async with FileSessionStore(root) as reopened:
        msgs = await reopened.get_messages("chat-1")
        assert [text_content(m.message) for m in msgs] == ["hello world"]

    async with FileSessionStore(root) as store:
        with pytest.raises(ValueError):
            await store.get_session("../escape")


def _files_containing(root: Path, needle: bytes) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and needle in p.read_bytes()]


@pytest.mark.parametrize("backend", ["file", "sqlite"])
async def test_encrypted_stores_roundtrip_without_plaintext_at_rest(
    tmp_path: Path, backend: str
) -> None:
    codec = AesCodec(_AES_KEY)
    msg = UserMessage.from_content("top-secret")
    if backend == "file":
        session: BaseSessionStore = FileSessionStore(tmp_path / "s", codec=codec)
        kv: BaseKVStore = FileKVStore(tmp_path / "kv", codec=codec)
    else:
        session = SqliteSessionStore(tmp_path / "s.db", codec=codec)
        kv = SqliteKVStore(tmp_path / "kv.db", codec=codec)

    async with session, kv:
        await session.append_messages("t-1", [msg])
        await kv.put(("ns",), "k", {"body": "top-secret"})
        assert [s.message for s in await session.get_messages("t-1")] == [msg]
        assert await kv.get(("ns",), "k") == {"body": "top-secret"}

    assert _files_containing(tmp_path, b"top-secret") == []


def test_aes_codec_validation_and_tamper_detection() -> None:
    with pytest.raises(ValueError):
        AesCodec(b"short")

    codec = AesCodec(_AES_KEY)
    encoded = codec.encode({"a": 1})
    assert codec.decode(encoded) == {"a": 1}

    # Transparent plaintext read when enabled; rejected when disabled.
    plain = JsonCodec().encode({"plain": True})
    assert codec.decode(plain) == {"plain": True}
    strict = AesCodec(_AES_KEY, allow_plaintext_read=False)
    with pytest.raises(ValueError):
        strict.decode(plain)

    # Tampered ciphertext fails GCM verification.
    tampered = encoded[:-1] + bytes([encoded[-1] ^ 0xFF])
    with pytest.raises(ValueError):
        codec.decode(tampered)


async def test_inprocess_session_lock_conflict_queue_and_cleanup(
    tmp_path: Path,
) -> None:
    fast_fail = InProcessSessionLock(wait=False)
    async with fast_fail.acquire("s1"):
        assert fast_fail.active_count == 1
        with pytest.raises(SessionBusyError) as exc_info:
            async with fast_fail.acquire("s1"):
                pass
        assert exc_info.value.session_id == "s1"
        async with fast_fail.acquire("s2"):
            assert fast_fail.active_count == 2
    assert fast_fail.active_count == 0

    queuing = InProcessSessionLock(wait=True)
    order: list[str] = []
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder() -> None:
        async with queuing.acquire("sq"):
            order.append("holder_in")
            entered.set()
            await release.wait()
            order.append("holder_out")

    async def waiter() -> None:
        await entered.wait()
        async with queuing.acquire("sq"):
            order.append("waiter_in")

    async def cancelled_waiter() -> None:
        await entered.wait()
        async with queuing.acquire("sq"):
            order.append("never")

    t_hold = asyncio.create_task(holder())
    t_wait = asyncio.create_task(waiter())
    t_cancel = asyncio.create_task(cancelled_waiter())
    await entered.wait()
    await asyncio.sleep(0.01)
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel
    release.set()
    await asyncio.gather(t_hold, t_wait)
    assert order == ["holder_in", "holder_out", "waiter_in"]
    assert queuing.active_count == 0

    shared_lock = InProcessSessionLock(wait=False)
    async with (
        FileSessionStore(tmp_path / "f", session_lock=shared_lock) as fs,
        SqliteSessionStore(tmp_path / "s.db", session_lock=shared_lock) as sq,
    ):
        await sq.append_messages("s-lock", [UserMessage.from_content("m1")])
        await sq.save_compaction(
            "s-lock",
            CompactionRecord(
                up_to_seq=1,
                message=UserMessage.synthetic("<compact>\nsum\n</compact>"),
                usage=Usage(input_tokens=30, output_tokens=10, total_tokens=40),
            ),
        )
        loaded_cmp = await sq.get_latest_compaction("s-lock")
        assert loaded_cmp is not None
        assert loaded_cmp.usage == Usage(
            input_tokens=30, output_tokens=10, total_tokens=40
        )
        async with fs.acquire_session("s-lock"):
            with pytest.raises(SessionBusyError):
                await sq.rewind("s-lock", 0)
