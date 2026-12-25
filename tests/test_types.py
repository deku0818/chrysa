from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from chrysa import (
    COMPACT_TAG,
    REMINDER_TAG,
    AssistantMessage,
    InteractionRequest,
    PendingInteraction,
    Usage,
    UserMessage,
    workspace_slug,
    workspace_temp_dir,
    wrap_tag,
)
from chrysa.types import (
    context_window_tokens,
    estimate_tokens,
    message_size,
    truncate_utf8,
)


def test_truncate_utf8_respects_multibyte_boundaries() -> None:
    assert truncate_utf8("你好世界", 7) == "你好"
    with pytest.raises(ValueError):
        PendingInteraction(
            request=InteractionRequest(kind="ask"),
            stage="authorize",
            tool_call_ids=(),
        )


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


def test_usage_addition_aggregates_fields_and_nullable_total() -> None:
    u1 = Usage(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=40,
        cache_write_tokens=10,
        reasoning_tokens=5,
        total_tokens=120,
    )
    u2 = Usage(
        input_tokens=50,
        output_tokens=30,
        cache_read_tokens=20,
        cache_write_tokens=0,
        reasoning_tokens=10,
        total_tokens=80,
    )
    assert u1 + u2 == Usage(
        input_tokens=150,
        output_tokens=50,
        cache_read_tokens=60,
        cache_write_tokens=10,
        reasoning_tokens=15,
        total_tokens=200,
    )

    u_no_total = Usage(input_tokens=10, output_tokens=5, total_tokens=None)
    assert (u1 + u_no_total).total_tokens is None
    assert (u_no_total + u1).total_tokens is None
    assert (u1 + u_no_total).input_tokens == 110


def test_workspace_slug_and_temp_dir() -> None:
    assert workspace_slug("") == "-default"
    assert workspace_slug("   ") == "-default"
    assert workspace_slug("/") == "-root"
    assert workspace_slug("/y-codespaces/chrysa") == "-y-codespaces-chrysa"
    assert workspace_slug("/y-codespaces/chrysa/") == "-y-codespaces-chrysa"
    assert workspace_slug(Path("/Users/x/我的项目")) == "-Users-x-我的项目"
    assert workspace_slug(r"C:\Users\dev\chrysa") == "C-Users-dev-chrysa"
    assert workspace_slug(".") == workspace_slug(Path.cwd())

    expected = Path(tempfile.gettempdir()) / "-y-codespaces-chrysa" / "offload" / "s1"
    assert workspace_temp_dir("/y-codespaces/chrysa", "offload", "s1") == expected
    assert workspace_temp_dir("", "tasks") == (
        Path(tempfile.gettempdir()) / "-default" / "tasks"
    )
