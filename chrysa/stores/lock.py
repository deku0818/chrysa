from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class SessionBusyError(RuntimeError):
    def __init__(self, session_id: str, message: str | None = None) -> None:
        self.session_id = session_id
        super().__init__(
            message or f"Session {session_id!r} is already active in another operation"
        )


@runtime_checkable
class SessionLock(Protocol):
    def acquire(self, session_id: str) -> AbstractAsyncContextManager[None]: ...


@dataclass
class _LockEntry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    refs: int = 0


class InProcessSessionLock:
    """Process-local per-session mutex with automatic idle entry cleanup."""

    def __init__(self, wait: bool = False) -> None:
        self.wait = wait
        self._entries: dict[str, _LockEntry] = {}

    @property
    def active_count(self) -> int:
        return len(self._entries)

    @asynccontextmanager
    async def acquire(self, session_id: str) -> AsyncIterator[None]:
        entry = self._entries.get(session_id)
        if entry is not None and not self.wait and entry.lock.locked():
            raise SessionBusyError(session_id)
        if entry is None:
            entry = self._entries[session_id] = _LockEntry()

        entry.refs += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            entry.refs -= 1
            if entry.refs == 0 and self._entries.get(session_id) is entry:
                del self._entries[session_id]
