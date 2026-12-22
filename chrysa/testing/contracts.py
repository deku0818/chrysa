from __future__ import annotations

import asyncio

import pytest

from chrysa.stores.base import (
    BaseKVStore,
    BaseSessionStore,
    CompactionRecord,
    SessionRecord,
)
from chrysa.types.interaction import (
    InteractionRequest,
    InteractionStage,
    PendingInteraction,
)
from chrysa.types.messages import (
    AssistantMessage,
    DocumentBlock,
    ImageBlock,
    ServerToolResultBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
    text_content,
)


def _pending(
    interaction_id: str, tool_call_id: str, *, stage: InteractionStage = "authorize"
) -> PendingInteraction:
    return PendingInteraction(
        request=InteractionRequest(
            kind="ask", payload={"question": "Proceed?"}, interaction_id=interaction_id
        ),
        tool_call_id=tool_call_id,
        stage=stage,
        created_at=1000.0,
    )


class SessionStoreContract:
    """Reusable pytest contract suite for any BaseSessionStore implementation.

    Subclasses provide an async ``session_store`` fixture yielding a ready-to-use
    ``BaseSessionStore`` instance.
    """

    async def test_session_crud_and_workspace_filter(
        self, session_store: BaseSessionStore
    ) -> None:
        assert await session_store.get_session("missing") is None
        assert await session_store.delete_session("missing") is False

        await session_store.upsert_session(
            SessionRecord(
                session_id="t-1",
                workspace="/repo/a",
                created_at=100.0,
                updated_at=100.0,
                meta={"title": "First"},
            )
        )
        await session_store.upsert_session(
            SessionRecord(
                session_id="t-2",
                workspace="/repo/b",
                created_at=101.0,
                updated_at=200.0,
                meta={"title": "Second"},
            )
        )
        await session_store.upsert_session(
            SessionRecord(
                session_id="t-3",
                workspace="/repo/a",
                created_at=102.0,
                updated_at=300.0,
                meta={"title": "Third"},
            )
        )

        rec = await session_store.get_session("t-1")
        assert rec is not None
        assert rec.workspace == "/repo/a"
        assert rec.meta == {"title": "First"}

        all_sessions = await session_store.list_sessions()
        assert [s.session_id for s in all_sessions] == ["t-3", "t-2", "t-1"]

        repo_a = await session_store.list_sessions(workspace="/repo/a")
        assert [s.session_id for s in repo_a] == ["t-3", "t-1"]

        paged = await session_store.list_sessions(limit=2, offset=1)
        assert [s.session_id for s in paged] == ["t-2", "t-1"]

        assert await session_store.delete_session("t-2") is True
        assert await session_store.get_session("t-2") is None

    async def test_append_and_roundtrip_rich_messages(
        self, session_store: BaseSessionStore
    ) -> None:
        u1 = UserMessage(
            content=(
                TextBlock("analyze this"),
                ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
                DocumentBlock(
                    source_type="url",
                    data="https://example.com/a.pdf",
                    filename="a.pdf",
                ),
            ),
            meta={"ui": {"items": [{"text": "analyze this"}]}},
        )
        a1 = AssistantMessage(
            content=(
                ThinkingBlock(text="step 1", signature="sig-abc"),
                ServerToolUseBlock(id="srv_1", name="web_search", input={"query": "x"}),
                ServerToolResultBlock(
                    tool_use_id="srv_1",
                    name="web_search",
                    sources=({"title": "Doc", "url": "https://example.com"},),
                ),
                TextBlock("calling tool"),
            ),
            tool_calls=(
                ToolCall(
                    id="call_1",
                    name="read_file",
                    arguments={"path": "README.md"},
                    extra={"thought_signature": "tsig"},
                ),
            ),
            usage=Usage(
                input_tokens=120,
                output_tokens=40,
                cache_read_tokens=80,
                cache_write_tokens=20,
                reasoning_tokens=15,
            ),
            finish_reason="tool_calls",
            origin=("anthropic", "claude-sonnet"),
            provider_extra={"stop_details": "ok"},
        )
        tr1 = ToolResultMessage.from_content(
            "call_1", "read_file", "file body", is_error=False
        )

        stored = await session_store.append_messages(
            "t-rich", [u1, a1, tr1], workspace="/ws"
        )
        assert [s.seq for s in stored] == [1, 2, 3]

        session = await session_store.get_session("t-rich")
        assert session is not None
        assert session.workspace == "/ws"
        assert session.message_count == 3

        loaded = await session_store.get_messages("t-rich")
        assert [s.message for s in loaded] == [u1, a1, tr1]

        sliced = await session_store.get_messages("t-rich", after_seq=1, before_seq=3)
        assert [s.seq for s in sliced] == [2]

    async def test_compaction_and_history_paging(
        self, session_store: BaseSessionStore
    ) -> None:
        msgs = [UserMessage.from_content(f"m{i}") for i in range(1, 8)]
        await session_store.append_messages("t-cmp", msgs)

        compact_msg = UserMessage.synthetic("<compact>compact of 1..4</compact>")
        rec = CompactionRecord(up_to_seq=4, message=compact_msg)
        await session_store.save_compaction("t-cmp", rec)
        # Re-saving the same compaction id upserts instead of duplicating.
        await session_store.save_compaction("t-cmp", rec)
        assert len(await session_store.list_compactions("t-cmp")) == 1

        active = await session_store.load_active_context("t-cmp")
        assert active.compaction is not None
        assert active.compaction.message == compact_msg
        assert [s.seq for s in active.tail] == [5, 6, 7]

        p1 = await session_store.page_history("t-cmp", limit=3)
        assert [s.seq for s in p1.messages] == [5, 6, 7]
        assert p1.next_cursor == 5

        p2 = await session_store.page_history(
            "t-cmp", before_seq=p1.next_cursor, limit=3
        )
        assert [s.seq for s in p2.messages] == [2, 3, 4]
        assert p2.next_cursor == 2

        p3 = await session_store.page_history(
            "t-cmp", before_seq=p2.next_cursor, limit=3
        )
        assert [s.seq for s in p3.messages] == [1]
        assert p3.next_cursor is None

    async def test_rewind_cleans_messages_compactions_and_pending(
        self, session_store: BaseSessionStore
    ) -> None:
        msgs = [UserMessage.from_content(f"m{i}") for i in range(1, 7)]
        await session_store.append_messages("t-rw", msgs)
        await session_store.save_compaction(
            "t-rw",
            CompactionRecord(up_to_seq=2, message=UserMessage.from_content("c2")),
        )
        await session_store.save_compaction(
            "t-rw",
            CompactionRecord(up_to_seq=5, message=UserMessage.from_content("c5")),
        )
        await session_store.save_pending("t-rw", _pending("int-1", "call_1"))

        deleted = await session_store.rewind("t-rw", 3)
        assert deleted == 3

        remaining = await session_store.get_messages("t-rw")
        assert [s.seq for s in remaining] == [1, 2, 3]
        session = await session_store.get_session("t-rw")
        assert session is not None
        assert session.message_count == 3

        latest_cmp = await session_store.get_latest_compaction("t-rw")
        assert latest_cmp is not None
        assert latest_cmp.up_to_seq == 2
        assert await session_store.list_pending("t-rw") == []

    async def test_fork_copies_prefix_and_valid_compactions(
        self, session_store: BaseSessionStore
    ) -> None:
        msgs = [UserMessage.from_content(f"m{i}") for i in range(1, 6)]
        await session_store.append_messages("t-src", msgs, workspace="/proj")
        await session_store.save_compaction(
            "t-src",
            CompactionRecord(up_to_seq=2, message=UserMessage.from_content("c2")),
        )
        await session_store.save_compaction(
            "t-src",
            CompactionRecord(up_to_seq=4, message=UserMessage.from_content("c4")),
        )

        forked = await session_store.fork("t-src", "t-branch", up_to_seq=3)
        assert forked.session_id == "t-branch"
        assert forked.workspace == "/proj"
        assert forked.message_count == 3

        branch_msgs = await session_store.get_messages("t-branch")
        assert [text_content(s.message) for s in branch_msgs] == ["m1", "m2", "m3"]

        branch_cmps = await session_store.list_compactions("t-branch")
        assert [c.up_to_seq for c in branch_cmps] == [2]

        # Appending to branch does not touch source.
        await session_store.append_messages(
            "t-branch", [UserMessage.from_content("branch-only")]
        )
        assert len(await session_store.get_messages("t-src")) == 5

        with pytest.raises(ValueError):
            await session_store.fork("t-src", "t-branch")
        with pytest.raises(KeyError):
            await session_store.fork("no-such-src", "t-other")

    async def test_pending_interaction_lifecycle(
        self, session_store: BaseSessionStore
    ) -> None:
        await session_store.append_messages("t-pend", [UserMessage.from_content("hi")])
        assert await session_store.list_pending("t-pend") == []
        assert await session_store.clear_pending("t-pend") is False

        pending = _pending("req-42", "call_9", stage="tool")
        await session_store.save_pending("t-pend", pending)
        assert await session_store.get_pending("t-pend", "req-42") == pending

        pending2 = _pending("req-43", "call_10")
        await session_store.save_pending("t-pend", pending2)
        all_pending = await session_store.list_pending("t-pend")
        assert {p.interaction_id for p in all_pending} == {"req-42", "req-43"}
        assert await session_store.get_pending("t-pend", "req-43") == pending2

        assert await session_store.clear_pending("t-pend", "wrong-id") is False
        assert len(await session_store.list_pending("t-pend")) == 2

        assert await session_store.clear_pending("t-pend", "req-42") is True
        assert [
            p.interaction_id for p in await session_store.list_pending("t-pend")
        ] == ["req-43"]
        assert await session_store.clear_pending("t-pend") is True
        assert await session_store.list_pending("t-pend") == []

    async def test_concurrent_appends_preserve_monotonic_seq(
        self, session_store: BaseSessionStore
    ) -> None:
        results = await asyncio.gather(
            *(
                session_store.append_messages(
                    "t-conc", [UserMessage.from_content(f"item-{i}")]
                )
                for i in range(10)
            )
        )
        seqs = sorted(item[0].seq for item in results)
        assert seqs == list(range(1, 11))


class KVStoreContract:
    """Reusable pytest contract suite for any BaseKVStore implementation."""

    async def test_kv_crud_namespaces_and_prefix(self, kv_store: BaseKVStore) -> None:
        ns1 = ("user-1", "memory")
        ns2 = ("user-1/memory",)

        assert await kv_store.get(ns1, "a") is None
        assert await kv_store.delete(ns1, "a") is False

        await kv_store.put(ns1, "notes/100%_done.md", {"body": "a"})
        await kv_store.put(ns1, "notes/100x_done.md", {"body": "b"})
        await kv_store.put(ns1, "other/file.md", {"body": "c"})
        await kv_store.put(ns2, "notes/100%_done.md", {"body": "isolated"})

        assert await kv_store.get(ns1, "notes/100%_done.md") == {"body": "a"}
        assert await kv_store.get(ns2, "notes/100%_done.md") == {"body": "isolated"}

        # Overwrite
        await kv_store.put(ns1, "notes/100%_done.md", {"body": "updated"})
        assert await kv_store.get(ns1, "notes/100%_done.md") == {"body": "updated"}

        # Prefix listing must escape LIKE wildcards (% and _)
        assert await kv_store.list_keys(ns1) == [
            "notes/100%_done.md",
            "notes/100x_done.md",
            "other/file.md",
        ]
        assert await kv_store.list_keys(ns1, prefix="notes/100%_") == [
            "notes/100%_done.md"
        ]

        assert await kv_store.delete(ns1, "other/file.md") is True
        assert await kv_store.get(ns1, "other/file.md") is None

        cleared = await kv_store.clear_namespace(ns1)
        assert cleared == 2
        assert await kv_store.list_keys(ns1) == []
        assert await kv_store.get(ns2, "notes/100%_done.md") == {"body": "isolated"}


class ModelClientContract:
    """Reusable pytest contract suite for any BaseModelClient implementation.

    Subclasses provide an async ``model_client`` fixture returning a client
    configured to answer a simple text prompt.
    """

    async def test_stream_yields_completed_message(self, model_client) -> None:
        from chrysa.llm.base import ModelCompletedEvent, ModelRequest
        from chrysa.types.events import TextDeltaEvent

        req = ModelRequest(messages=(UserMessage.from_content("Say hello"),))
        events = [ev async for ev in model_client.stream(req)]
        completed = [ev for ev in events if isinstance(ev, ModelCompletedEvent)]
        assert len(completed) == 1
        assert completed[0].message.origin == model_client.origin
        deltas = "".join(ev.delta for ev in events if isinstance(ev, TextDeltaEvent))
        assert text_content(completed[0].message) == deltas

    async def test_complete_returns_assistant_message(self, model_client) -> None:
        from chrysa.llm.base import ModelRequest

        req = ModelRequest(messages=(UserMessage.from_content("Say hello"),))
        msg = await model_client.complete(req)
        assert isinstance(msg, AssistantMessage)
        assert text_content(msg)
