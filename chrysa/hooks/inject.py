from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

from chrysa.hooks.schema import HookContext
from chrysa.types.messages import Message, TextBlock, UserMessage
from chrysa.types.xml import render_tagged

CTX_DIGEST_KEY = "ctx_digest"


@runtime_checkable
class ContextProvider(Protocol):
    """Source of one state-tracked injected context block.

    Injected only when unseen or changed; its digest is carried forward in
    ``meta["ctx_digest"]``. A transient ``None`` or whitespace-only result
    keeps the previous digest so unchanged blocks are not re-sent on recovery.
    """

    key: str
    tag: str | None

    async def provide(self, ctx: HookContext) -> str | None: ...


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _latest_ctx_digest(messages: Sequence[Message]) -> dict[str, str]:
    for msg in reversed(messages):
        digest = msg.meta.get(CTX_DIGEST_KEY)
        if isinstance(digest, dict):
            return digest
    return {}


class ContextInjector:
    """Cache-friendly incremental context injector over ContextProviders."""

    def __init__(self, providers: Sequence[ContextProvider] = ()) -> None:
        self._providers: list[ContextProvider] = list(providers)

    def register(self, provider: ContextProvider) -> None:
        self._providers.append(provider)

    async def inject(
        self,
        message: UserMessage,
        history: Sequence[Message],
        ctx: HookContext,
    ) -> UserMessage:
        if not self._providers:
            return message

        prev_digest = _latest_ctx_digest(history)
        new_digest = dict(prev_digest)
        blocks: list[TextBlock] = []

        for provider in self._providers:
            content = await provider.provide(ctx)
            if not content or not content.strip():
                continue
            digest = _hash_text(content)
            if prev_digest.get(provider.key) == digest:
                continue
            new_digest[provider.key] = digest
            rendered = render_tagged(provider.tag, content)
            if rendered:
                blocks.append(TextBlock(rendered))

        if not blocks and not new_digest:
            return message
        return replace(
            message,
            injected=(*blocks, *message.injected),
            meta={**message.meta, CTX_DIGEST_KEY: new_digest},
        )
