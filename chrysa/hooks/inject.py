from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from chrysa.hooks.schema import HookAddition, HookResult
from chrysa.types.messages import Message, TextBlock, UserMessage

CONTEXT_DIGEST_KEY = "context_digest"
CONTEXT_DIGEST_GEN_KEY = "context_digest_gen"


def latest_context_digest(messages: Sequence[Message]) -> dict[str, str]:
    best_rank = (-1, -1)
    best_digest: dict[str, str] = {}
    for idx, msg in enumerate(messages):
        if isinstance(digest := msg.meta.get(CONTEXT_DIGEST_KEY), dict):
            rank = (_msg_digest_gen(msg), idx)
            if rank >= best_rank:
                best_rank, best_digest = rank, digest
    return best_digest


def apply_hook_additions(
    message: UserMessage,
    results: Iterable[HookResult],
    history: Sequence[Message] = (),
    *,
    reset_digest: bool = False,
) -> UserMessage:
    """Prepend rendered HookAddition blocks onto a UserMessage with optional
    ``key``-based incremental SHA-256 deduplication."""
    prior_digest = latest_context_digest(history)
    base_digest = {} if reset_digest else prior_digest
    items, new_digest = _collect_additions(results, base_digest)
    write_digest = bool(new_digest) or (reset_digest and bool(prior_digest))
    if not items and not write_digest:
        return message
    meta = dict(message.meta)
    for _, item_meta in items:
        meta.update(item_meta)
    if write_digest:
        meta[CONTEXT_DIGEST_KEY] = new_digest
        meta[CONTEXT_DIGEST_GEN_KEY] = _latest_digest_gen(history) + 1
    blocks = tuple(TextBlock(text) for text, _ in items)
    return replace(message, injected=(*blocks, *message.injected), meta=meta)


def build_hook_reminders(
    results: Iterable[HookResult],
    history: Sequence[Message] = (),
) -> list[UserMessage]:
    """Convert HookAddition items from PostToolUse / Stop into synthetic
    UserMessages, honoring ``key`` deduplication when present."""
    prior_digest = latest_context_digest(history)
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
                CONTEXT_DIGEST_KEY: new_digest,
                CONTEXT_DIGEST_GEN_KEY: _latest_digest_gen(history) + 1,
            },
        )
    return messages


def _msg_digest_gen(msg: Message) -> int:
    raw = msg.meta.get(CONTEXT_DIGEST_GEN_KEY)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else 0


def _latest_digest_gen(messages: Sequence[Message]) -> int:
    return max((_msg_digest_gen(msg) for msg in messages), default=0)


def _collect_additions(
    results: Iterable[HookResult],
    base_digest: dict[str, str],
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, str]]:
    new_digest = dict(base_digest)
    items: list[tuple[str, dict[str, Any]]] = []

    for res in results:
        if not isinstance(res, HookAddition) or not res.text.strip():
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
