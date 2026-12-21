from __future__ import annotations

from chrysa.types import (
    COMPACT_TAG,
    REMINDER_TAG,
    AssistantMessage,
    Usage,
    UserMessage,
    context_window_tokens,
    estimate_tokens,
    message_size,
    truncate_text_to_max_bytes,
    wrap_tag,
)


def test_truncate_text_respects_utf8_boundaries() -> None:
    assert truncate_text_to_max_bytes("你好世界", 7) == "你好"


def test_context_window_tokens_anchors_on_last_usage() -> None:
    u1 = UserMessage.from_content("a" * 300)
    a1 = AssistantMessage.from_content(
        "b" * 300, usage=Usage(input_tokens=500, output_tokens=100)
    )
    u2 = UserMessage.from_content("c" * 30)
    assert context_window_tokens([u1, a1, u2]) == 600 + estimate_tokens(
        message_size(u2)
    )
    assert context_window_tokens([u1, u2]) == estimate_tokens(
        message_size(u1) + message_size(u2)
    )


def test_xml_wrap_tag_is_idempotent() -> None:
    wrapped = wrap_tag(REMINDER_TAG, "keep going")
    assert wrapped == "<system-reminder>\nkeep going\n</system-reminder>"
    assert wrap_tag(REMINDER_TAG, wrapped) == wrapped
    assert wrap_tag(COMPACT_TAG, "   ") == ""
