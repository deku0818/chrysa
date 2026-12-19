from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

from chrysa.hooks.schema import HookContext
from chrysa.types.messages import (
    Message,
    TextBlock,
    UserMessage,
    is_real_user_turn,
)
from chrysa.types.xml import render_tagged

CTX_DIGEST_KEY = "ctx_digest"


@runtime_checkable
class ContextProvider(Protocol):
    """Source of one injected context block.

    ``every == 0`` (state): injected only when unseen or changed; its digest is
    carried forward in ``meta["ctx_digest"]``. A transient ``None`` keeps the
    previous digest so frozen blocks are not re-sent on recovery.
    ``every > 0`` (nudge): injected every ``every`` real user turns without
    entering the digest.
    """

    key: str
    tag: str | None
    every: int

    async def provide(self, ctx: HookContext) -> str | None: ...


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _latest_ctx_digest(messages: Sequence[Message]) -> dict[str, str]:
    for msg in reversed(messages):
        digest = msg.meta.get(CTX_DIGEST_KEY)
        if isinstance(digest, dict):
            return digest
    return {}


def strip_ctx_digest(message: Message) -> Message:
    if CTX_DIGEST_KEY not in message.meta:
        return message
    return replace(
        message, meta={k: v for k, v in message.meta.items() if k != CTX_DIGEST_KEY}
    )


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
        turn = sum(1 for m in history if is_real_user_turn(m)) + 1

        for provider in self._providers:
            if provider.every > 0 and turn > 1 and (turn - 1) % provider.every != 0:
                continue
            content = await provider.provide(ctx)
            if not content or not content.strip():
                continue
            if provider.every == 0:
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
