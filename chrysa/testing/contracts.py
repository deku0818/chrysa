from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from chrysa.llm.base import ModelCompletedEvent, ModelRequest
from chrysa.stores.base import (
    BaseKVStore,
    BaseSessionStore,
    CompactionRecord,
    SessionRecord,
)
from chrysa.types.events import TextDeltaEvent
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
                title="First Title",
                workspace="/repo/a",
                created_at=100.0,
                updated_at=100.0,
                meta={"tag": "v1"},
            )
        )
        await session_store.upsert_session(
            SessionRecord(
                session_id="t-2",
                title="Second Title",
                workspace="/repo/b",
                created_at=101.0,
                updated_at=200.0,
                meta={"tag": "v2"},
            )
        )
        await session_store.upsert_session(
            SessionRecord(
                session_id="t-3",
                title="Third Title",
                workspace="/repo/a",
                created_at=102.0,
                updated_at=300.0,
                meta={"tag": "v3"},
            )
        )

        rec = await session_store.get_session("t-1")
        assert rec is not None
        assert rec.title == "First Title"
        assert rec.workspace == "/repo/a"
        assert rec.meta == {"tag": "v1"}

        await session_store.append_messages("t-1", [UserMessage.from_content("ping")])
        rec_after = await session_store.get_session("t-1")
        assert rec_after is not None
        assert rec_after.title == "First Title"
        assert rec_after.meta == {"tag": "v1"}
        assert rec_after.message_count == 1

        await session_store.upsert_session(
            SessionRecord(
                session_id="t-1",
                title="Renamed First Title",
                workspace="/repo/a",
                created_at=9999.0,
                updated_at=rec_after.updated_at,
                meta={"tag": "v1-renamed"},
            )
        )
        rec_renamed = await session_store.get_session("t-1")
        assert rec_renamed is not None
        assert rec_renamed.title == "Renamed First Title"
        assert rec_renamed.meta == {"tag": "v1-renamed"}
        assert rec_renamed.created_at == 100.0
        assert rec_renamed.message_count == 1
        assert len(await session_store.list_turns("t-1")) == 1
        assert len(await session_store.search("ping", session_id="t-1")) == 1

        all_sessions = await session_store.list_sessions()
        assert [s.session_id for s in all_sessions] == ["t-1", "t-3", "t-2"]

        repo_a = await session_store.list_sessions(workspace="/repo/a")
        assert [s.session_id for s in repo_a] == ["t-1", "t-3"]

        paged = await session_store.list_sessions(limit=2, offset=1)
        assert [s.session_id for s in paged] == ["t-3", "t-2"]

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
        await session_store.save_compaction("t-cmp", rec)
        assert len(await session_store.list_compactions("t-cmp")) == 1

        ctx = await session_store.get_model_context("t-cmp")
        assert ctx.compaction is not None
        assert ctx.compaction.message == compact_msg
        assert [s.seq for s in ctx.tail] == [5, 6, 7]
        assert ctx.messages[0] == compact_msg
        assert [text_content(m) for m in ctx.messages[1:]] == ["m5", "m6", "m7"]

        p1 = await session_store.get_history("t-cmp", limit=3)
        assert [s.seq for s in p1.messages] == [5, 6, 7]
        assert (p1.before_seq, p1.after_seq) == (5, None)

        p2 = await session_store.get_history("t-cmp", before_seq=p1.before_seq, limit=3)
        assert [s.seq for s in p2.messages] == [2, 3, 4]
        assert (p2.before_seq, p2.after_seq) == (2, 4)

        p3 = await session_store.get_history("t-cmp", before_seq=p2.before_seq, limit=3)
        assert [s.seq for s in p3.messages] == [1]
        assert (p3.before_seq, p3.after_seq) == (None, 1)

        f1 = await session_store.get_history("t-cmp", after_seq=p3.after_seq, limit=3)
        assert [s.seq for s in f1.messages] == [2, 3, 4]
        assert (f1.before_seq, f1.after_seq) == (2, 4)

        f2 = await session_store.get_history("t-cmp", after_seq=f1.after_seq, limit=3)
        assert [s.seq for s in f2.messages] == [5, 6, 7]
        assert (f2.before_seq, f2.after_seq) == (5, None)

        mid = await session_store.get_history("t-cmp", around_seq=4, limit=3)
        assert [s.seq for s in mid.messages] == [3, 4, 5]
        assert (mid.before_seq, mid.after_seq) == (3, 5)

        head = await session_store.get_history("t-cmp", around_seq=1, limit=3)
        assert [s.seq for s in head.messages] == [1, 2, 3]
        assert (head.before_seq, head.after_seq) == (None, 3)

        tail_win = await session_store.get_history("t-cmp", around_seq=7, limit=3)
        assert [s.seq for s in tail_win.messages] == [5, 6, 7]
        assert (tail_win.before_seq, tail_win.after_seq) == (5, None)

        for bad_kwargs in (
            {"limit": 0},
            {"limit": 501},
            {"before_seq": 0},
            {"after_seq": -1},
            {"around_seq": 0},
            {"before_seq": 3, "after_seq": 1},
            {"before_seq": 3, "around_seq": 2},
        ):
            with pytest.raises(ValueError):
                await session_store.get_history("t-cmp", **bad_kwargs)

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
        await session_store.save_pending("t-rw", _make_pending("int-1", "call_1"))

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
        await session_store.upsert_session(
            SessionRecord(session_id="t-src", title="Origin Title", workspace="/proj")
        )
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
        assert forked.title == "Origin Title"
        assert forked.workspace == "/proj"
        assert forked.message_count == 3

        renamed_fork = await session_store.fork(
            "t-src", "t-branch-2", up_to_seq=2, title="Custom Branch"
        )
        assert renamed_fork.title == "Custom Branch"

        branch_msgs = await session_store.get_messages("t-branch")
        assert [text_content(s.message) for s in branch_msgs] == ["m1", "m2", "m3"]

        branch_cmps = await session_store.list_compactions("t-branch")
        assert [c.up_to_seq for c in branch_cmps] == [2]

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

        pending = _make_pending("req-42", "call_9", stage="tool", created_at=2000.0)
        await session_store.save_pending("t-pend", pending)
        assert await session_store.get_pending("t-pend", "req-42") == pending

        pending2 = _make_pending("req-43", "call_10", created_at=1000.0)
        pending3 = _make_pending("req-41", "call_11", created_at=1000.0)
        await session_store.save_pending("t-pend", pending2)
        await session_store.save_pending("t-pend", pending3)
        all_pending = await session_store.list_pending("t-pend")
        assert [p.interaction_id for p in all_pending] == [
            "req-41",
            "req-43",
            "req-42",
        ]
        assert await session_store.get_pending("t-pend", "req-43") == pending2

        assert await session_store.clear_pending("t-pend", "wrong-id") is False
        assert len(await session_store.list_pending("t-pend")) == 3

        assert await session_store.clear_pending("t-pend", "req-42") is True
        assert [
            p.interaction_id for p in await session_store.list_pending("t-pend")
        ] == ["req-41", "req-43"]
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

    async def test_list_turns_outline_and_rewind_sync(
        self, session_store: BaseSessionStore
    ) -> None:
        assert await session_store.list_turns("missing") == []
        with pytest.raises(ValueError):
            await session_store.list_turns("missing", preview_chars=0)

        u1 = UserMessage(
            content=(
                TextBlock("支持左侧会话\n  快速定位"),
                ImageBlock(
                    source_type="base64", data="AQIDBAUGBwg=", media_type="image/png"
                ),
            ),
            injected=(TextBlock("INJECTED_HOOK_NOISE"),),
        )
        a1_step = AssistantMessage(
            content=(
                ThinkingBlock(text="SECRET_THINKING_NOISE", signature="sig"),
                TextBlock("先查看   stores   结构"),
            ),
            tool_calls=(ToolCall(id="c1", name="read_file", arguments={"p": "a.py"}),),
        )
        tr1 = ToolResultMessage.from_content("c1", "read_file", "TOOL_RESULT_NOISE")
        syn = UserMessage.synthetic("SYNTHETIC_CONTINUATION_NOISE")
        a1_final = AssistantMessage.from_content("最终方案：采用\n轻量文本投影")

        await session_store.append_messages("t-turns", [u1])
        await session_store.append_messages("t-turns", [a1_step])
        await session_store.append_messages("t-turns", [tr1, syn])
        await session_store.append_messages("t-turns", [a1_final])

        u2 = UserMessage(
            content=(
                DocumentBlock(
                    source_type="url",
                    data="https://example.com/spec.pdf",
                    filename="spec.pdf",
                ),
            )
        )
        a2_tool_only = AssistantMessage(
            content=(ThinkingBlock(text="thinking only"),),
            tool_calls=(ToolCall(id="c2", name="grep", arguments={"q": "x"}),),
        )
        tr2 = ToolResultMessage.from_content("c2", "grep", "hit")
        await session_store.append_messages("t-turns", [u2, a2_tool_only, tr2])

        turns = await session_store.list_turns("t-turns")
        assert len(turns) == 2

        t1, t2 = turns
        assert (t1.turn_index, t1.user_seq, t1.end_seq) == (1, 1, 5)
        assert t1.input_preview == "支持左侧会话 快速定位"
        assert t1.output_preview == "最终方案：采用 轻量文本投影"
        assert (t1.assistant_seq, t1.has_image, t1.has_document) == (5, True, False)

        assert (t2.turn_index, t2.user_seq, t2.end_seq) == (2, 6, 8)
        assert (t2.input_preview, t2.output_preview) == ("", "")
        assert (t2.assistant_seq, t2.has_image, t2.has_document) == (None, False, True)

        short_turns = await session_store.list_turns("t-turns", preview_chars=6)
        assert short_turns[0].input_preview == "支持左侧会话"
        assert short_turns[0].output_preview == "最终方案：采"

        await session_store.rewind("t-turns", up_to_seq=3)
        rewound_turns = await session_store.list_turns("t-turns")
        assert len(rewound_turns) == 1
        assert (rewound_turns[0].user_seq, rewound_turns[0].end_seq) == (1, 3)
        assert rewound_turns[0].output_preview == "先查看 stores 结构"
        assert rewound_turns[0].assistant_seq == 2

    async def test_search_ignores_non_conversational_noise(
        self, session_store: BaseSessionStore
    ) -> None:
        await self._seed_search_sessions(session_store)
        for noise in (
            "INJECTED_SECRET_TAG",
            "THINKING_SECRET_TAG",
            "TOOL_ARG_SECRET_TAG",
            "TOOL_RESULT_SECRET_TAG",
            "SYNTHETIC_SECRET_TAG",
            "BASE64_MEDIA_NOISE",
        ):
            assert await session_store.search(noise) == []
        assert await session_store.search("   ") == []
        assert await session_store.search("kv cache", scopes=set()) == []

    async def test_search_ranking_pagination_and_filters(
        self, session_store: BaseSessionStore
    ) -> None:
        await self._seed_search_sessions(session_store)

        kv_hits = await session_store.search("kv cache")
        assert [
            (h.session_id, h.session_title, h.workspace, h.scope, h.seq, h.turn_seq)
            for h in kv_hits
        ] == [
            ("s-new", "左侧会话快速定位方案", "/ws/b", "input", 1, 1),
            ("s-old", "KV Cache 架构讨论 100%_done", "/ws/a", "title", None, None),
            ("s-old", "KV Cache 架构讨论 100%_done", "/ws/a", "output", 5, 1),
            ("s-old", "KV Cache 架构讨论 100%_done", "/ws/a", "input", 1, 1),
        ]

        capped = await session_store.search("kv cache", per_session_limit=2)
        assert [(h.session_id, h.scope, h.seq) for h in capped] == [
            ("s-new", "input", 1),
            ("s-old", "title", None),
            ("s-old", "output", 5),
        ]

        paged_hits = await session_store.search("kv cache", limit=2, offset=1)
        assert [(h.session_id, h.scope, h.seq) for h in paged_hits] == [
            ("s-old", "title", None),
            ("s-old", "output", 5),
        ]

        assert [
            (h.session_id, h.scope)
            for h in await session_store.search("kv cache", scopes={"title"})
        ] == [("s-old", "title")]
        assert [
            (h.session_id, h.scope, h.seq)
            for h in await session_store.search("kv cache", scopes={"output"})
        ] == [("s-old", "output", 5)]
        assert [
            h.session_id
            for h in await session_store.search("kv cache", workspace="/ws/b")
        ] == ["s-new"]
        assert [
            (h.scope, h.seq)
            for h in await session_store.search("快速定位", session_id="s-new")
        ] == [("title", None), ("output", 2), ("input", 1)]
        assert len(await session_store.search("定位", session_id="s-new")) == 3

    async def test_search_literal_escaping_and_snippet_whitespace(
        self, session_store: BaseSessionStore
    ) -> None:
        await self._seed_search_sessions(session_store)

        literal_pct = await session_store.search("100%_done")
        assert [(h.session_id, h.scope) for h in literal_pct] == [
            ("s-old", "title"),
            ("s-old", "output"),
        ]
        assert await session_store.search("100xxdone") == []

        quoted = await session_store.search('"KV Cache"')
        assert [(h.session_id, h.scope, h.seq) for h in quoted] == [
            ("s-old", "input", 1)
        ]

        await session_store.append_messages(
            "s-new",
            [UserMessage.from_content("前缀上下文" + (" " * 400) + "长空白锚点")],
        )
        padded_hits = await session_store.search(
            "长空白锚点", session_id="s-new", snippet_chars=30
        )
        assert len(padded_hits) == 1
        assert padded_hits[0].snippet == "前缀上下文 长空白锚点"

    async def test_search_tracks_fork_rewind_and_delete(
        self, session_store: BaseSessionStore
    ) -> None:
        await self._seed_search_sessions(session_store)

        await session_store.fork(
            "s-old", "s-forked", up_to_seq=2, title="Forked KV Cache"
        )
        fork_hits = await session_store.search("kv cache", session_id="s-forked")
        assert [(h.scope, h.seq) for h in fork_hits] == [("title", None), ("input", 1)]

        await session_store.rewind("s-old", up_to_seq=2)
        after_rewind = await session_store.search("kv cache", session_id="s-old")
        assert [(h.scope, h.seq) for h in after_rewind] == [
            ("title", None),
            ("input", 1),
        ]

        await session_store.delete_session("s-old")
        assert await session_store.search("kv cache", session_id="s-old") == []

    async def test_search_rejects_invalid_arguments(
        self, session_store: BaseSessionStore
    ) -> None:
        for bad_kwargs in (
            {"scopes": {"invalid"}},  # type: ignore[dict-item]
            {"limit": 0},
            {"offset": -1},
            {"snippet_chars": 0},
            {"per_session_limit": 0},
        ):
            with pytest.raises(ValueError):
                await session_store.search("kv", **bad_kwargs)

    async def _seed_search_sessions(self, session_store: BaseSessionStore) -> None:
        await session_store.upsert_session(
            SessionRecord(
                session_id="s-old",
                title="KV Cache 架构讨论 100%_done",
                workspace="/ws/a",
                created_at=10.0,
                updated_at=10.0,
            )
        )
        await session_store.append_messages(
            "s-old",
            [
                UserMessage(
                    content=(
                        TextBlock('请问 "KV Cache" 在压缩后如何保持稳定？'),
                        ImageBlock(
                            source_type="base64",
                            data="BASE64_MEDIA_NOISE_XYZ",
                            media_type="image/png",
                        ),
                    ),
                    injected=(TextBlock("INJECTED_SECRET_TAG"),),
                ),
                AssistantMessage(
                    content=(
                        ThinkingBlock(text="THINKING_SECRET_TAG"),
                        TextBlock("正在检查 Compactor..."),
                    ),
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="inspect",
                            arguments={"secret": "TOOL_ARG_SECRET_TAG"},
                        ),
                    ),
                ),
                ToolResultMessage.from_content(
                    "tc1", "inspect", "TOOL_RESULT_SECRET_TAG"
                ),
                UserMessage.synthetic("SYNTHETIC_SECRET_TAG"),
                AssistantMessage.from_content(
                    "回答：kv cache 通过固定前缀与 100%_done 校验保持命中。"
                ),
            ],
            workspace="/ws/a",
        )
        s_old = await session_store.get_session("s-old")
        assert s_old is not None
        await session_store.upsert_session(replace(s_old, updated_at=100.0))

        await session_store.upsert_session(
            SessionRecord(
                session_id="s-new",
                title="左侧会话快速定位方案",
                workspace="/ws/b",
                created_at=20.0,
                updated_at=20.0,
            )
        )
        await session_store.append_messages(
            "s-new",
            [
                UserMessage.from_content("要支持左侧快速定位，也要考虑 KV Cache"),
                AssistantMessage.from_content("可以复用轻量投影表实现快速定位。"),
            ],
            workspace="/ws/b",
        )
        s_new = await session_store.get_session("s-new")
        assert s_new is not None
        await session_store.upsert_session(replace(s_new, updated_at=200.0))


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

        await kv_store.put(ns1, "notes/100%_done.md", {"body": "updated"})
        assert await kv_store.get(ns1, "notes/100%_done.md") == {"body": "updated"}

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
        req = ModelRequest(messages=(UserMessage.from_content("Say hello"),))
        events = [ev async for ev in model_client.stream(req)]
        completed = [ev for ev in events if isinstance(ev, ModelCompletedEvent)]
        assert len(completed) == 1
        assert completed[0].message.origin == model_client.origin
        deltas = "".join(ev.delta for ev in events if isinstance(ev, TextDeltaEvent))
        assert text_content(completed[0].message) == deltas

    async def test_complete_returns_assistant_message(self, model_client) -> None:
        req = ModelRequest(messages=(UserMessage.from_content("Say hello"),))
        msg = await model_client.complete(req)
        assert isinstance(msg, AssistantMessage)
        assert text_content(msg)


def _make_pending(
    interaction_id: str,
    tool_call_id: str,
    *,
    stage: InteractionStage = "authorize",
    created_at: float = 1000.0,
) -> PendingInteraction:
    return PendingInteraction(
        request=InteractionRequest(
            kind="ask", payload={"question": "Proceed?"}, interaction_id=interaction_id
        ),
        stage=stage,
        tool_call_ids=(tool_call_id,),
        created_at=created_at,
    )
