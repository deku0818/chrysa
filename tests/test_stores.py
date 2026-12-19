from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from chrysa.stores import (
    POSTGRES_KV_SCHEMA,
    POSTGRES_SESSION_SCHEMAS,
    SQLITE_KV_SCHEMA,
    SQLITE_SESSION_SCHEMAS,
    AesCodec,
    BaseKVStore,
    BaseSessionStore,
    FileKVStore,
    FileSessionStore,
    InMemoryKVStore,
    InMemorySessionStore,
    JsonCodec,
    PostgresKVStore,
    PostgresSessionStore,
    SqliteKVStore,
    SqliteSessionStore,
)
from chrysa.testing import KVStoreContract, SessionStoreContract
from chrysa.types import UserMessage, text_content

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


class TestFileSessionStoreEncrypted(SessionStoreContract):
    @pytest.fixture
    async def session_store(self, tmp_path: Path) -> AsyncIterator[BaseSessionStore]:
        async with FileSessionStore(
            tmp_path / "sessions_enc", codec=AesCodec(_AES_KEY)
        ) as store:
            yield store


class TestSqliteSessionStore(SessionStoreContract):
    @pytest.fixture
    async def session_store(self, tmp_path: Path) -> AsyncIterator[BaseSessionStore]:
        async with SqliteSessionStore(tmp_path / "sessions.db") as store:
            yield store


class TestSqliteSessionStoreEncrypted(SessionStoreContract):
    @pytest.fixture
    async def session_store(self, tmp_path: Path) -> AsyncIterator[BaseSessionStore]:
        async with SqliteSessionStore(
            tmp_path / "sessions_enc.db", codec=AesCodec(_AES_KEY)
        ) as store:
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


class TestSqliteKVStoreEncrypted(KVStoreContract):
    @pytest.fixture
    async def kv_store(self, tmp_path: Path) -> AsyncIterator[BaseKVStore]:
        async with SqliteKVStore(
            tmp_path / "kv_enc.db", codec=AesCodec(_AES_KEY)
        ) as store:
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
class TestPostgresSessionStoreEncrypted(SessionStoreContract):
    @pytest.fixture
    async def session_store(self) -> AsyncIterator[BaseSessionStore]:
        assert _PG_DSN is not None
        async with PostgresSessionStore(
            _PG_DSN, min_size=2, max_size=6, codec=AesCodec(_AES_KEY)
        ) as store:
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


async def test_file_store_encrypted_hides_plaintext(tmp_path: Path) -> None:
    root = tmp_path / "enc"
    async with FileSessionStore(root, codec=AesCodec(_AES_KEY)) as store:
        await store.append_messages(
            "secret-1", [UserMessage.from_content("top-secret")]
        )

    raw_text = (root / "secret-1" / "messages.jsonl").read_text(encoding="utf-8")
    assert "top-secret" not in raw_text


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


def test_schema_metadata_exported() -> None:
    assert [s.name for s in SQLITE_SESSION_SCHEMAS] == [
        "chrysa_sessions",
        "chrysa_messages",
        "chrysa_compactions",
        "chrysa_pending_interactions",
    ]
    assert [s.name for s in POSTGRES_SESSION_SCHEMAS] == [
        s.name for s in SQLITE_SESSION_SCHEMAS
    ]
    assert SQLITE_KV_SCHEMA.name == "chrysa_kv"
    assert POSTGRES_KV_SCHEMA.name == "chrysa_kv"
