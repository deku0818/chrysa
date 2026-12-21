from __future__ import annotations

import json

import pytest

from chrysa.types import (
    DOCUMENT_SIZE_BYTES,
    IMAGE_SIZE_BYTES,
    AssistantMessage,
    DocumentBlock,
    ImageBlock,
    Message,
    ServerToolResultBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
    block_size,
    context_window_tokens,
    estimate_tokens,
    from_data,
    message_size,
    text_content,
    text_size,
    thinking_content,
    to_data,
    truncate_text_to_max_bytes,
    wire_text,
)


def test_message_roundtrip_all_variants() -> None:
    user = UserMessage(
        content=(
            TextBlock("hello"),
            ImageBlock(
                source_type="url", data="https://img/1.png", media_type="image/png"
            ),
            DocumentBlock(source_type="base64", data="JVBERi0=", filename="doc.pdf"),
        ),
        injected=(TextBlock("<env>\nws: /a\n</env>"),),
        meta={"ts": 12345},
    )
    assistant = AssistantMessage(
        content=(
            ThinkingBlock(text="hmm", signature="sig", redacted_data="enc"),
            ServerToolUseBlock(id="s1", name="web_search", input={"q": "chrysa"}),
            ServerToolResultBlock(
                tool_use_id="s1",
                name="web_search",
                sources=({"title": "A", "url": "https://a.test"},),
                raw={"ok": True},
            ),
            TextBlock("done"),
        ),
        tool_calls=(
            ToolCall(id="c1", name="echo", arguments={"x": 1}, extra={"k": "v"}),
        ),
        usage=Usage(input_tokens=10, output_tokens=5, cache_read_tokens=4),
        finish_reason="stop",
        origin=("openai", "gpt-5"),
        provider_extra={"raw": 1},
        interrupted=True,
        meta={"tag": "x"},
    )
    tool_res = ToolResultMessage.from_content("c1", "echo", "ok", is_error=True)

    for msg in (user, assistant, tool_res):
        raw = json.loads(json.dumps(to_data(msg)))
        assert from_data(Message, raw) == msg

    assert text_content(user) == "hello"
    assert wire_text(user) == "<env>\nws: /a\n</env>hello"
    assert user.wire_content[0] == TextBlock("<env>\nws: /a\n</env>")
    assert user.wire_content[1] == TextBlock("hello")
    synth = UserMessage.synthetic("<compact>summary</compact>")
    assert synth.content == ()
    assert text_content(synth) == ""
    assert wire_text(synth) == "<compact>summary</compact>"
    assert message_size(synth) == text_size("<compact>summary</compact>")
    assert text_content(assistant) == "done"
    assert thinking_content(assistant) == "hmm"
    assert assistant.usage is not None
    assert assistant.usage.window_tokens == 15


def test_sizing_and_context_window_tokens() -> None:
    assert text_size("你好") == 6
    assert block_size(ImageBlock("url", "https://x")) == IMAGE_SIZE_BYTES
    assert block_size(DocumentBlock("url", "https://x")) == DOCUMENT_SIZE_BYTES

    assert truncate_text_to_max_bytes("你好世界", 7) == "你好"
    with pytest.raises(ValueError):
        truncate_text_to_max_bytes("abc", 0)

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
    from chrysa.types import COMPACT_TAG, REMINDER_TAG, wrap_tag

    wrapped = wrap_tag(REMINDER_TAG, "keep going")
    assert wrapped == "<system-reminder>\nkeep going\n</system-reminder>"
    assert wrap_tag(REMINDER_TAG, wrapped) == wrapped
    assert wrap_tag(COMPACT_TAG, "   ") == ""


def test_user_message_from_content_custom_id() -> None:
    msg = UserMessage.from_content("hello", id="custom-id-1")
    assert msg.id == "custom-id-1"
    assert text_content(msg) == "hello"
