from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from chrysa.hooks.schema import HookAdditionalContext, HookResult
from chrysa.types.messages import Message, TextBlock, UserMessage

CTX_DIGEST_KEY = "ctx_digest"
CTX_DIGEST_GEN_KEY = "ctx_digest_gen"


def latest_ctx_digest(messages: Sequence[Message]) -> dict[str, str]:
    best_rank: tuple[int, int] | None = None
    best_digest: dict[str, str] = {}
    for idx, msg in enumerate(messages):
        digest = msg.meta.get(CTX_DIGEST_KEY)
        if not isinstance(digest, dict):
            continue
        raw_gen = msg.meta.get(CTX_DIGEST_GEN_KEY)
        gen = (
            raw_gen if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 0
        )
        rank = (gen, idx)
        if best_rank is None or rank >= best_rank:
            best_rank = rank
            best_digest = digest
    return best_digest


def apply_hook_additions(
    message: UserMessage,
    results: Iterable[HookResult],
    history: Sequence[Message] = (),
    *,
    reset_digest: bool = False,
) -> UserMessage:
    """Prepend rendered HookAdditionalContext blocks onto a UserMessage with
    optional ``key``-based incremental SHA-256 deduplication."""
    prior_digest = latest_ctx_digest(history)
    base_digest = {} if reset_digest else prior_digest
    items, new_digest = _collect_additions(results, base_digest)
    write_digest = bool(new_digest) or (reset_digest and bool(prior_digest))
    if not items and not write_digest:
        return message
    meta = dict(message.meta)
    for _, item_meta in items:
        if item_meta:
            meta.update(item_meta)
    if write_digest:
        meta[CTX_DIGEST_KEY] = new_digest
        meta[CTX_DIGEST_GEN_KEY] = _latest_ctx_digest_gen(history) + 1
    blocks = tuple(TextBlock(text) for text, _ in items)
    return replace(message, injected=(*blocks, *message.injected), meta=meta)


def build_hook_reminders(
    results: Iterable[HookResult],
    history: Sequence[Message] = (),
) -> list[UserMessage]:
    """Convert HookAdditionalContext items from PostToolUse / Stop into
    synthetic UserMessages, honoring ``key`` deduplication when present."""
    prior_digest = latest_ctx_digest(history)
    items, new_digest = _collect_additions(results, prior_digest)
    if not items:
        return []
    messages = [UserMessage.synthetic(text, meta) for text, meta in items]
    if new_digest and new_digest != prior_digest:
        last = messages[-1]
        messages[-1] = replace(
            last,
            meta={
                **last.meta,
                CTX_DIGEST_KEY: new_digest,
                CTX_DIGEST_GEN_KEY: _latest_ctx_digest_gen(history) + 1,
            },
        )
    return messages


def _latest_ctx_digest_gen(messages: Sequence[Message]) -> int:
    return max(
        (
            gen
            for msg in messages
            if isinstance((gen := msg.meta.get(CTX_DIGEST_GEN_KEY)), int)
            and not isinstance(gen, bool)
        ),
        default=0,
    )


def _collect_additions(
    results: Iterable[HookResult],
    base_digest: dict[str, str],
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, str]]:
    new_digest = dict(base_digest)
    items: list[tuple[str, dict[str, Any]]] = []

    for res in results:
        if not isinstance(res, HookAdditionalContext) or not res.text.strip():
            continue
        if res.key:
            digest = _hash_text(res.text)
            if new_digest.get(res.key) == digest:
                continue
            new_digest[res.key] = digest
        if rendered := res.render():
            items.append((rendered, res.meta))

    return items, new_digest


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
