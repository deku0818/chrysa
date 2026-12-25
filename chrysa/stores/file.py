from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Concatenate, ParamSpec, TypeVar

from chrysa.stores._projection import (
    ProjectedMessage,
    needs_initial_turn_seq,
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
from chrysa.stores.codec import PayloadCodec
from chrysa.stores.lock import LocalSessionLock, SessionLock
from chrysa.types.interaction import PendingInteraction
from chrysa.types.messages import Message
from chrysa.types.paths import atomic_write

P = ParamSpec("P")
R = TypeVar("R")


class FileSessionStore(BaseSessionStore):
    """Zero-dependency local filesystem store (one directory per session, JSONL logs).

    Layout per session: ``meta.json``, ``messages.jsonl``, ``index.jsonl``,
    ``compactions.jsonl``, ``pending.json``. Payloads go through the codec;
    envelopes stay readable.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        codec: PayloadCodec | None = None,
        session_lock: SessionLock | None = None,
    ) -> None:
        super().__init__(codec, session_lock=session_lock)
        self.root_dir = Path(root_dir)
        self._io_lock = LocalSessionLock(wait=True)

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return await self._locked(session_id, self._read_session)

    async def upsert_session(self, record: SessionRecord) -> None:
        def _op(sid: str) -> None:
            existing = self._read_session(sid)
            created_at = existing.created_at if existing else record.created_at
            count = _count_jsonl(self._path(sid, "messages.jsonl"))
            self._write_session(
                sid, replace(record, created_at=created_at, message_count=count)
            )

        await self._locked(record.session_id, _op)

    async def list_sessions(
        self, *, workspace: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SessionRecord]:
        def _op() -> list[SessionRecord]:
            if not self.root_dir.exists():
                return []
            return [
                rec
                for entry in self.root_dir.iterdir()
                if entry.is_dir()
                and (rec := self._read_session(entry.name)) is not None
                and (workspace is None or rec.workspace == workspace)
            ]

        sessions = await asyncio.to_thread(_op)
        sessions.sort(key=lambda s: (s.updated_at, s.session_id), reverse=True)
        return sessions[offset : offset + limit]

    async def delete_session(self, session_id: str) -> bool:
        def _op(sid: str) -> bool:
            session_dir = self._path(sid)
            if not session_dir.exists():
                return False
            shutil.rmtree(session_dir)
            return True

        return await self._locked(session_id, _op)

    async def append_messages(
        self,
        session_id: str,
        messages: Sequence[Message],
        *,
        workspace: str | None = None,
    ) -> list[StoredMessage]:
        return await self._locked(
            session_id, self._append_messages, list(messages), workspace
        )

    async def get_messages(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        before_seq: int | None = None,
        limit: int | None = None,
        reverse: bool = False,
    ) -> list[StoredMessage]:
        def _op(sid: str) -> list[StoredMessage]:
            rows = [
                row
                for row in _read_jsonl(self._path(sid, "messages.jsonl"))
                if row["seq"] > after_seq
                and (before_seq is None or row["seq"] < before_seq)
            ]
            if reverse:
                rows.reverse()
            return [
                StoredMessage(
                    seq=row["seq"],
                    message=self._unpack(Message, row["payload"]),
                    created_at=row["created_at"],
                )
                for row in rows[:limit]
            ]

        return await self._locked(session_id, _op)

    async def delete_messages_after(self, session_id: str, seq: int) -> int:
        def _op(sid: str) -> int:
            kept, deleted = _truncate_jsonl(
                self._path(sid, "messages.jsonl"), "seq", seq
            )
            if deleted == 0:
                return 0
            _truncate_jsonl(self._path(sid, "index.jsonl"), "seq", seq)
            if (session := self._read_session(sid)) is not None:
                self._write_session(
                    sid, replace(session, updated_at=time.time(), message_count=kept)
                )
            return deleted

        return await self._locked(session_id, _op)

    async def save_compaction(
        self, session_id: str, compaction: CompactionRecord
    ) -> None:
        def _op(sid: str) -> None:
            path = self._path(sid, "compactions.jsonl")
            rows = [
                row
                for row in _read_jsonl(path)
                if (row.get("id") or self._unpack(CompactionRecord, row["payload"]).id)
                != compaction.id
            ]
            rows.append(
                {
                    "id": compaction.id,
                    "up_to_seq": compaction.up_to_seq,
                    "payload": self._pack(compaction),
                }
            )
            rows.sort(key=lambda r: r["up_to_seq"])
            _write_jsonl(path, rows)

        await self._locked(session_id, _op)

    async def get_latest_compaction(self, session_id: str) -> CompactionRecord | None:
        items = await self.list_compactions(session_id)
        return items[-1] if items else None

    async def list_compactions(self, session_id: str) -> list[CompactionRecord]:
        return await self._locked(
            session_id,
            lambda sid: [
                self._unpack(CompactionRecord, row["payload"])
                for row in _read_jsonl(self._path(sid, "compactions.jsonl"))
            ],
        )

    async def delete_compactions_after(self, session_id: str, seq: int) -> int:
        return await self._locked(
            session_id,
            lambda sid: _truncate_jsonl(
                self._path(sid, "compactions.jsonl"), "up_to_seq", seq
            )[1],
        )

    async def save_pending(self, session_id: str, pending: PendingInteraction) -> None:
        def _op(sid: str) -> None:
            items = self._read_pending(sid)
            items[pending.interaction_id] = self._pack(pending)
            self._write_pending(sid, items)

        await self._locked(session_id, _op)

    async def get_pending(
        self, session_id: str, interaction_id: str
    ) -> PendingInteraction | None:
        def _op(sid: str) -> PendingInteraction | None:
            packed = self._read_pending(sid).get(interaction_id)
            return self._unpack(PendingInteraction, packed) if packed else None

        return await self._locked(session_id, _op)

    async def list_pending(self, session_id: str) -> list[PendingInteraction]:
        return await self._locked(
            session_id,
            lambda sid: sorted(
                (
                    self._unpack(PendingInteraction, val)
                    for val in self._read_pending(sid).values()
                ),
                key=lambda p: (p.created_at, p.interaction_id),
            ),
        )

    async def clear_pending(
        self, session_id: str, interaction_id: str | None = None
    ) -> bool:
        def _op(sid: str) -> bool:
            items = self._read_pending(sid)
            if interaction_id is None:
                self._write_pending(sid, {})
                return bool(items)
            if items.pop(interaction_id, None) is None:
                return False
            self._write_pending(sid, items)
            return True

        return await self._locked(session_id, _op)

    async def setup(self) -> None:
        await asyncio.to_thread(self.root_dir.mkdir, parents=True, exist_ok=True)

    async def _load_projected(
        self, session_id: str
    ) -> tuple[int, list[ProjectedMessage]]:
        def _op(sid: str) -> tuple[int, list[ProjectedMessage]]:
            session = self._read_session(sid)
            if session is None or session.message_count == 0:
                return 0, []
            return session.message_count, self._read_index_entries(sid)

        return await self._locked(session_id, _op)

    async def _locked(
        self,
        session_id: str,
        fn: Callable[Concatenate[str, P], R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        async with self._io_lock.acquire(session_id):
            return await asyncio.to_thread(fn, session_id, *args, **kwargs)

    def _path(self, session_id: str, *parts: str) -> Path:
        return self.root_dir.joinpath(_validate_session_id(session_id), *parts)

    def _pack(self, value: Any) -> str:
        return _pack_blob(encode_record(self.codec, value))

    def _unpack(self, tp: Any, text: str) -> Any:
        return decode_record(self.codec, tp, _unpack_blob(text))

    def _read_session(self, session_id: str) -> SessionRecord | None:
        path = self._path(session_id, "meta.json")
        if not path.exists():
            return None
        outer = _read_json(path)
        title = (
            str(self.codec.decode(_unpack_blob(outer["title"]))["title"])
            if "title" in outer
            else ""
        )
        return SessionRecord(
            session_id=outer["session_id"],
            title=title,
            workspace=outer["workspace"],
            created_at=outer["created_at"],
            updated_at=outer["updated_at"],
            message_count=outer["message_count"],
            meta=self.codec.decode(_unpack_blob(outer["meta"])),
        )

    def _write_session(self, session_id: str, record: SessionRecord) -> None:
        _write_json(
            self._path(session_id, "meta.json"),
            {
                "session_id": record.session_id,
                "workspace": record.workspace,
                "created_at": record.created_at,
                "updated_at": record.updated_at,
                "message_count": record.message_count,
                "title": _pack_blob(self.codec.encode({"title": record.title})),
                "meta": _pack_blob(self.codec.encode(record.meta)),
            },
        )

    def _append_messages(
        self, session_id: str, messages: Sequence[Message], workspace: str | None
    ) -> list[StoredMessage]:
        now = time.time()
        session = self._read_session(session_id) or SessionRecord(
            session_id=session_id, created_at=now
        )
        path = self._path(session_id, "messages.jsonl")
        rows = _read_jsonl(path)
        next_seq = rows[-1]["seq"] + 1 if rows else 1
        appended = [
            StoredMessage(seq=next_seq + i, message=msg, created_at=now)
            for i, msg in enumerate(messages)
        ]
        _append_jsonl(
            path,
            (
                {"seq": s.seq, "created_at": now, "payload": self._pack(s.message)}
                for s in appended
            ),
        )
        self._append_projected_index(session_id, appended)
        ws = session.workspace if workspace is None else workspace
        self._write_session(
            session_id,
            replace(
                session,
                workspace=ws,
                updated_at=now,
                message_count=len(rows) + len(appended),
            ),
        )
        return appended

    def _append_projected_index(
        self, session_id: str, appended: Sequence[StoredMessage]
    ) -> None:
        init_seq = (
            next(
                (
                    e.seq
                    for e in reversed(self._read_index_entries(session_id))
                    if e.kind == "input"
                ),
                None,
            )
            if needs_initial_turn_seq(appended)
            else None
        )
        if projected := project_messages(appended, init_seq):
            _append_jsonl(
                self._path(session_id, "index.jsonl"),
                (
                    {"seq": e.seq, "created_at": e.created_at, "payload": self._pack(e)}
                    for e in projected
                ),
            )

    def _read_index_entries(self, session_id: str) -> list[ProjectedMessage]:
        return [
            self._unpack(ProjectedMessage, row["payload"])
            for row in _read_jsonl(self._path(session_id, "index.jsonl"))
        ]

    def _read_pending(self, session_id: str) -> dict[str, str]:
        path = self._path(session_id, "pending.json")
        return _read_json(path) if path.exists() else {}

    def _write_pending(self, session_id: str, items: dict[str, str]) -> None:
        path = self._path(session_id, "pending.json")
        if items:
            _write_json(path, items)
        else:
            path.unlink(missing_ok=True)


class FileKVStore(BaseKVStore):
    """Zero-dependency local filesystem KV store."""

    def __init__(
        self, root_dir: str | Path, *, codec: PayloadCodec | None = None
    ) -> None:
        super().__init__(codec)
        self.root_dir = Path(root_dir)
        self._lock = asyncio.Lock()

    async def get(self, namespace: tuple[str, ...], key: str) -> dict[str, Any] | None:
        def _op() -> dict[str, Any] | None:
            path = self._key_path(namespace, key)
            if not path.exists():
                return None
            return self.codec.decode(_unpack_blob(_read_json(path)["value"]))

        return await self._locked(_op)

    async def put(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None:
        payload = {"key": key, "value": _pack_blob(self.codec.encode(value))}
        await self._locked(_write_json, self._key_path(namespace, key), payload)

    async def delete(self, namespace: tuple[str, ...], key: str) -> bool:
        def _op() -> bool:
            path = self._key_path(namespace, key)
            if not path.exists():
                return False
            path.unlink()
            return True

        return await self._locked(_op)

    async def list_keys(
        self, namespace: tuple[str, ...], *, prefix: str = ""
    ) -> list[str]:
        def _op() -> list[str]:
            keys = (_read_json(e)["key"] for e in self._entries(namespace))
            return sorted(k for k in keys if k.startswith(prefix))

        return await self._locked(_op)

    async def clear_namespace(self, namespace: tuple[str, ...]) -> int:
        def _op() -> int:
            count = len(self._entries(namespace))
            shutil.rmtree(self._ns_dir(namespace), ignore_errors=True)
            return count

        return await self._locked(_op)

    async def setup(self) -> None:
        await asyncio.to_thread(self.root_dir.mkdir, parents=True, exist_ok=True)

    async def _locked(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        async with self._lock:
            return await asyncio.to_thread(fn, *args, **kwargs)

    def _ns_dir(self, namespace: tuple[str, ...]) -> Path:
        return self.root_dir / _hash_name("\x00".join(namespace), 32)

    def _key_path(self, namespace: tuple[str, ...], key: str) -> Path:
        return self._ns_dir(namespace) / f"{_hash_name(key)}.json"

    def _entries(self, namespace: tuple[str, ...]) -> list[Path]:
        ns_dir = self._ns_dir(namespace)
        if not ns_dir.exists():
            return []
        return [e for e in ns_dir.iterdir() if e.is_file() and e.suffix == ".json"]


_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_B64_PREFIX = "b64:"


def _validate_session_id(session_id: str) -> str:
    if session_id in (".", "..") or not _SAFE_SESSION_RE.match(session_id):
        raise ValueError(f"Invalid session_id for file store: {session_id!r}")
    return session_id


def _write_json(path: Path, data: Any) -> None:
    atomic_write(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_line(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    atomic_write(path, "".join(_dump_line(r) for r in rows).encode("utf-8"))


def _append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(_dump_line(row) for row in rows)
        handle.flush()
        os.fsync(handle.fileno())


def _truncate_jsonl(path: Path, seq_key: str, max_seq: int) -> tuple[int, int]:
    rows = _read_jsonl(path)
    kept = [row for row in rows if row[seq_key] <= max_seq]
    deleted = len(rows) - len(kept)
    if deleted:
        if kept:
            _write_jsonl(path, kept)
        else:
            path.unlink(missing_ok=True)
    return len(kept), deleted


def _pack_blob(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
        if "\n" not in text and not text.startswith(_B64_PREFIX):
            return text
    except UnicodeDecodeError:
        pass
    return _B64_PREFIX + base64.b64encode(raw).decode("ascii")


def _unpack_blob(text: str) -> bytes:
    if text.startswith(_B64_PREFIX):
        return base64.b64decode(text[len(_B64_PREFIX) :])
    return text.encode("utf-8")


def _hash_name(value: str, length: int = 64) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
