from __future__ import annotations

import json
from collections.abc import Sequence
from typing import assert_never

from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    ServerToolResultBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    UserMessage,
)

# Conservative lower bound biased toward CJK (~2.8 B/tok) so compaction triggers
# slightly early rather than overflowing the provider context window.
BYTES_PER_TOKEN = 3
IMAGE_TOKEN_ESTIMATE = 1600
DOCUMENT_TOKEN_ESTIMATE = 3000
IMAGE_SIZE_BYTES = IMAGE_TOKEN_ESTIMATE * BYTES_PER_TOKEN
DOCUMENT_SIZE_BYTES = DOCUMENT_TOKEN_ESTIMATE * BYTES_PER_TOKEN
PRE_COMPACT_USAGE_IDS_KEY = "pre_compact_usage_ids"


def text_size(text: str) -> int:
    return len(text.encode("utf-8"))


def block_size(block: ContentBlock) -> int:
    match block:
        case TextBlock() | ThinkingBlock():
            return text_size(block.text)
        case ImageBlock():
            return IMAGE_SIZE_BYTES
        case DocumentBlock():
            return DOCUMENT_SIZE_BYTES
        case ServerToolUseBlock():
            return text_size(block.name) + _json_size(block.input)
        case ServerToolResultBlock():
            return _json_size(block.sources)
        case _:
            assert_never(block)


def message_size(message: Message) -> int:
    blocks = (
        message.wire_content if isinstance(message, UserMessage) else message.content
    )
    total = sum(block_size(b) for b in blocks)
    if isinstance(message, AssistantMessage):
        total += sum(
            text_size(tc.name) + _json_size(tc.arguments) for tc in message.tool_calls
        )
    return total


def estimate_tokens(size_bytes: int) -> int:
    return size_bytes // BYTES_PER_TOKEN


def truncate_text_to_max_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def context_window_tokens(messages: Sequence[Message]) -> int:
    stale_ids = _pre_compact_usage_ids(messages)
    tail_bytes = 0
    for msg in reversed(messages):
        if (
            isinstance(msg, AssistantMessage)
            and msg.usage is not None
            and msg.id not in stale_ids
        ):
            return msg.usage.window_tokens + estimate_tokens(tail_bytes)
        tail_bytes += message_size(msg)
    return estimate_tokens(tail_bytes)


def _pre_compact_usage_ids(messages: Sequence[Message]) -> frozenset[str]:
    if not messages:
        return frozenset()
    raw = messages[0].meta.get(PRE_COMPACT_USAGE_IDS_KEY)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return frozenset()
    return frozenset(item for item in raw if isinstance(item, str))


def _json_size(value: object) -> int:
    return text_size(json.dumps(value, ensure_ascii=False))
