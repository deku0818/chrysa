from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chrysa.compact import Compactor
from chrysa.hooks import (
    CallableHook,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookRegistry,
)
from chrysa.interaction import (
    Allow,
    Ask,
    Deny,
    DurableInteractionChannel,
    InProcessInteractionChannel,
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
)
from chrysa.llm import (
    BaseModelClient,
    ModelCompletedEvent,
    PromptTooLongError,
    RateLimitError,
    TransientModelError,
)
from chrysa.observability import NullObserver
from chrysa.runner import AgentRunner, DrainToken, Inbox, RunContext, RunnerConfig
from chrysa.stores import (
    InMemorySessionStore,
    InProcessSessionLock,
    SessionBusyError,
    SqliteSessionStore,
)
from chrysa.testing import FakeModelClient, ScriptedTurn
from chrysa.tools import ToolContext, tool
from chrysa.types import (
    AssistantMessage,
    CompactedEvent,
    CompactEndEvent,
    CompactStartEvent,
    ErrorEvent,
    ImageBlock,
    InteractionRequestedEvent,
    InterjectionEvent,
    OutputTruncatedEvent,
    PendingInteraction,
    RunPausedEvent,
    TextBlock,
    TextDeltaEvent,
    ToolCall,
    ToolCallStartEvent,
    ToolResultMessage,
    TurnEndEvent,
    TurnRollbackEvent,
    Usage,
    UsageEvent,
    UserMessage,
    text_content,
)


async def test_parallel_tools_allowed_does_not_wait_for_ask_and_preserves_order() -> (
    None
):
    allowed_ran = asyncio.Event()
    channel = InProcessInteractionChannel()

    @tool
    async def fast_read(path: str) -> str:
        allowed_ran.set()
        return f"read:{path}"

    @tool
    async def risky_run(cmd: str) -> str:
        return f"ran:{cmd}"

    class _Authorizer:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            if call.name == "risky_run":
                return Ask(
                    InteractionRequest(
                        kind="tool_approval", payload={"cmd": call.arguments["cmd"]}
                    )
                )
            return Allow()

    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c_ask", name="risky_run", arguments={"cmd": "rm"}),
                    ToolCall(id="c_ok", name="fast_read", arguments={"path": "a.txt"}),
                )
            ),
            ScriptedTurn(text="All done."),
        ]
    )
    store = InMemorySessionStore()
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[fast_read, risky_run],
        authorizer=_Authorizer(),
        interaction=channel,
    )

    events = []
    async for ev in runner.run("t-par", "do both"):
        events.append(ev)
        if isinstance(ev, InteractionRequestedEvent):
            # Allowed sibling MUST already be running/finished without waiting for approval.
            await asyncio.wait_for(allowed_ran.wait(), timeout=1.0)
            channel.resolve(
                InteractionResponse(
                    interaction_id=ev.pending.interaction_id, decision="approve"
                )
            )

    stored = await store.get_messages("t-par")
    tool_results = [
        s.message for s in stored if isinstance(s.message, ToolResultMessage)
    ]
    # Persisted in original tool_calls order: c_ask first, then c_ok.
    assert [m.tool_call_id for m in tool_results] == ["c_ask", "c_ok"]
    assert [text_content(m) for m in tool_results] == ["ran:rm", "read:a.txt"]


async def test_durable_pause_and_resume_across_approval_and_ask(tmp_path: Path) -> None:
    async with SqliteSessionStore(tmp_path / "durable.db") as store:
        channel = DurableInteractionChannel(store)

        @tool
        async def deploy(env: str) -> str:
            return f"deployed:{env}"

        @tool
        async def ask_user(question: str, ctx: ToolContext) -> str:
            assert ctx.request_interaction is not None
            reply = await ctx.request_interaction(
                InteractionRequest(kind="tool_approval", payload={"question": question})
            )
            if isinstance(reply, PauseSignal):
                return ""
            return str(reply.data.get("answer", ""))

        class _Auth:
            async def authorize(self, call: ToolCall, ctx: ToolContext):
                if call.name == "deploy":
                    return Ask(
                        InteractionRequest(
                            kind="deploy_approval",
                            payload={"env": call.arguments["env"]},
                        )
                    )
                return Allow()

        model = FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(id="c1", name="deploy", arguments={"env": "prod"}),
                    )
                ),
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(
                            id="c2", name="ask_user", arguments={"question": "Confirm?"}
                        ),
                    )
                ),
                ScriptedTurn(text="Shipped!"),
            ]
        )
        runner = AgentRunner(
            model=model,
            store=store,
            tools=[deploy, ask_user],
            authorizer=_Auth(),
            interaction=channel,
        )

        # Resume semantics follow the stage the runner recorded, never the
        # caller-chosen kind: an authorizer kind other than "tool_approval" must
        # still execute on approval, and a tool asking with kind "tool_approval"
        # must receive the answer instead of being re-executed.
        r1 = await runner.run_to_completion("t-dur", "deploy prod")
        assert r1.paused is not None
        assert r1.paused.stage == "authorize"
        assert r1.paused.request.kind == "deploy_approval"
        assert len(await store.list_pending("t-dur")) == 1

        # 2. Resume approval -> runs deploy -> model calls ask_user -> pauses on ask
        resumed_events = [
            ev
            async for ev in runner.resume(
                "t-dur",
                r1.paused.interaction_id,
                InteractionResponse(
                    interaction_id=r1.paused.interaction_id, decision="approve"
                ),
            )
        ]
        paused2 = [e.pending for e in resumed_events if isinstance(e, RunPausedEvent)]
        assert len(paused2) == 1
        assert paused2[0].stage == "tool"
        assert paused2[0].request.kind == "tool_approval"

        # 3. Resume ask -> model finishes via resume_to_completion
        final_result = await runner.resume_to_completion(
            "t-dur",
            paused2[0].interaction_id,
            InteractionResponse(
                interaction_id=paused2[0].interaction_id,
                decision="answer",
                data={"answer": "Yes, go ahead"},
            ),
        )
        done = [e for e in final_result.events if isinstance(e, TurnEndEvent)]
        assert len(done) == 1
        assert final_result.assistant_message is not None
        assert text_content(final_result.assistant_message) == "Shipped!"
        assert await store.list_pending("t-dur") == []
        tool_texts = [
            text_content(s.message)
            for s in await store.get_messages("t-dur")
            if isinstance(s.message, ToolResultMessage)
        ]
        assert tool_texts == ["deployed:prod", "Yes, go ahead"]


async def test_compaction_and_ptl_forced_retry_preserves_full_history() -> None:
    store = InMemorySessionStore()
    compactor = Compactor(threshold=0.8)

    @tool
    def ping() -> str:
        return "pong"

    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="r2", usage=Usage(input_tokens=20, output_tokens=5)),
            ScriptedTurn(error=PromptTooLongError("context window exceeded")),
            ScriptedTurn(text="Compacted turns 1 and 2."),
            ScriptedTurn(text="r3 after compact"),
            ScriptedTurn(text="Offline compact summary."),
        ],
        context_window=200_000,
    )
    runner = AgentRunner(
        model=model,
        system_prompt="SYS-PREFIX",
        store=store,
        tools=[ping],
        compactor=compactor,
    )

    await runner.run_to_completion("t-ptl", "u1")
    await runner.run_to_completion("t-ptl", "u2")
    r3 = await runner.run_to_completion("t-ptl", "u3")

    assert r3.assistant_message is not None
    assert text_content(r3.assistant_message) == "r3 after compact"
    assert any(isinstance(e, CompactStartEvent) and e.force is True for e in r3.events)
    assert any(isinstance(e, CompactedEvent) for e in r3.events)
    assert any(isinstance(e, CompactEndEvent) and e.ok is True for e in r3.events)

    compact_req = model.requests[3]
    assert compact_req.system_prompt == "SYS-PREFIX"
    assert [t.name for t in compact_req.tools] == ["ping"]

    retried = model.requests[4].messages
    assert len(retried) == 1
    assert text_content(retried[0]) == ""
    assert text_content(retried[0], include_injected=True).startswith("<compact>")
    full_page = await store.page_history("t-ptl", limit=20)
    assert len(full_page.messages) == 6

    offline_ev = await runner.compact("t-ptl")
    assert offline_ev is not None
    assert isinstance(offline_ev, CompactedEvent)
    active2 = await store.load_active_context("t-ptl")
    assert active2.compaction is not None
    assert active2.tail == ()
    assert "Offline compact summary." in text_content(
        active2.compaction.message, include_injected=True
    )


async def test_compaction_ptl_fallback_and_empty_rejection() -> None:
    store = InMemorySessionStore()
    compactor = Compactor(threshold=0.5, ptl_retries=3, drop_ratio=0.5)
    model = FakeModelClient(
        [
            ScriptedTurn(text="a1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="a2", usage=Usage(input_tokens=60, output_tokens=5)),
            ScriptedTurn(error=PromptTooLongError("too long with image")),
            ScriptedTurn(error=PromptTooLongError("still too long")),
            ScriptedTurn(text="Trimmed compact."),
            ScriptedTurn(text="a3"),
        ],
        context_window=100,
    )
    runner = AgentRunner(model=model, store=store, compactor=compactor)

    await runner.run_to_completion(
        "t-fb",
        UserMessage.from_content(
            [
                TextBlock("u1 with image"),
                ImageBlock(source_type="base64", data="AQID", media_type="image/png"),
            ]
        ),
    )
    await runner.run_to_completion("t-fb", "u2")
    r3 = await runner.run_to_completion("t-fb", "u3")

    assert r3.assistant_message is not None
    assert text_content(r3.assistant_message) == "a3"
    assert any(isinstance(b, ImageBlock) for b in model.requests[2].messages[0].content)
    assert not any(
        isinstance(b, ImageBlock) for b in model.requests[3].messages[0].content
    )
    assert len(model.requests[4].messages) < len(model.requests[3].messages)
    assert isinstance(model.requests[4].messages[0], UserMessage)

    store2 = InMemorySessionStore()
    model2 = FakeModelClient(
        [
            ScriptedTurn(text="b1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="b2", usage=Usage(input_tokens=60, output_tokens=5)),
            ScriptedTurn(text="   "),
            ScriptedTurn(text="b3 still works"),
        ],
        context_window=100,
    )
    runner2 = AgentRunner(
        model=model2,
        store=store2,
        compactor=Compactor(threshold=0.5),
    )
    await runner2.run_to_completion("t-empty", "u1")
    await runner2.run_to_completion("t-empty", "u2")
    r3_empty = await runner2.run_to_completion("t-empty", "u3")
    assert r3_empty.assistant_message is not None
    assert text_content(r3_empty.assistant_message) == "b3 still works"
    assert any(
        isinstance(e, CompactEndEvent) and e.ok is False for e in r3_empty.events
    )


async def test_output_truncation_text_continuation_and_tool_call_rollback() -> None:
    store_txt = InMemorySessionStore()
    model_txt = FakeModelClient(
        [
            ScriptedTurn(
                text="Part 1.",
                finish_reason="length",
                usage=Usage(input_tokens=20, output_tokens=4096, total_tokens=4116),
            ),
            ScriptedTurn(
                text="Part 2.",
                finish_reason="length",
                usage=Usage(input_tokens=4130, output_tokens=4096, total_tokens=8226),
            ),
            ScriptedTurn(
                text="Part 3.",
                finish_reason="stop",
                usage=Usage(input_tokens=8240, output_tokens=100, total_tokens=8340),
            ),
        ]
    )
    res_txt = await AgentRunner(model=model_txt, store=store_txt).run_to_completion(
        "t-cont-txt", "write long report"
    )
    trunc_evs = [e for e in res_txt.events if isinstance(e, OutputTruncatedEvent)]
    assert [text_content(e.message) for e in trunc_evs] == ["Part 1.", "Part 2."]
    assert [e.max_tokens for e in trunc_evs] == [4096, 4096]
    assert not any(isinstance(e, TurnRollbackEvent) for e in res_txt.events)
    assert (
        res_txt.assistant_message
        and text_content(res_txt.assistant_message) == "Part 3."
    )

    stored_msgs = [s.message for s in await store_txt.get_messages("t-cont-txt")]
    assistant_msgs = [m for m in stored_msgs if isinstance(m, AssistantMessage)]
    assert [text_content(m) for m in assistant_msgs] == [
        "Part 1.",
        "Part 2.",
        "Part 3.",
    ]
    assert [m.finish_reason for m in assistant_msgs] == ["length", "length", "stop"]
    synth_prompts = [
        text_content(m, include_injected=True)
        for m in stored_msgs
        if isinstance(m, UserMessage) and m.meta.get("synthetic")
    ]
    assert len(synth_prompts) == 2 and all(
        "（4096 tokens）" in p for p in synth_prompts
    )

    store_tc = InMemorySessionStore()
    model_tc = FakeModelClient(
        [
            ScriptedTurn(
                text="half...",
                tool_calls=(ToolCall(id="c_cut", name="noop"),),
                finish_reason="length",
            ),
            ScriptedTurn(text="split cleanly", finish_reason="stop"),
        ],
        max_tokens=8192,
    )
    res_tc = await AgentRunner(
        model=model_tc,
        store=store_tc,
    ).run_to_completion("t-trunc-tc", "write big file")
    assert any(
        isinstance(e, TurnRollbackEvent)
        and e.reason == "tool_call_truncated"
        and e.attempt == 1
        for e in res_tc.events
    )
    assert (
        res_tc.assistant_message
        and text_content(res_tc.assistant_message) == "split cleanly"
    )
    retry_req_last = text_content(
        model_tc.requests[1].messages[-1], include_injected=True
    )
    assert "<system-reminder>" in retry_req_last and "（8192 tokens）" in retry_req_last
    stored_tc_texts = [
        text_content(s.message, include_injected=True)
        for s in await store_tc.get_messages("t-trunc-tc")
    ]
    assert not any("未完成的工具调用已被丢弃" in t for t in stored_tc_texts)

    model_tc2 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="c1", name="noop"),), finish_reason="length"
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c2", name="noop"),), finish_reason="length"
            ),
            ScriptedTurn(text="unreachable"),
        ]
    )
    res_tc2 = await AgentRunner(model=model_tc2).run_to_completion("t-trunc-tc2", "big")
    assert len(model_tc2.requests) == 2 and res_tc2.assistant_message is None
    assert any(
        isinstance(e, ErrorEvent) and e.code == "tool_call_truncated"
        for e in res_tc2.events
    )


async def test_malformed_tool_call_retries_once_then_drops() -> None:
    @tool
    def good() -> str:
        return "good-ok"

    # First attempt has malformed call (empty name) -> retries once -> succeeds cleanly.
    model = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="c1", name=""),)),
            ScriptedTurn(tool_calls=(ToolCall(id="c2", name="good"),)),
            ScriptedTurn(text="recovered"),
        ]
    )
    runner = AgentRunner(model=model, tools=[good])
    res = await runner.run_to_completion("t-mal1", "go")
    assert any(
        isinstance(e, TurnRollbackEvent) and e.reason == "malformed_tool_call"
        for e in res.events
    )
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "recovered"

    # Second malformed attempt drops invalid calls instead of looping forever.
    model2 = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="", name="good"),)),
            ScriptedTurn(
                text="fallback text",
                tool_calls=(ToolCall(id="", name="good"),),
            ),
        ]
    )
    runner2 = AgentRunner(model=model2, tools=[good])
    res2 = await runner2.run_to_completion("t-mal2", "go")
    assert res2.assistant_message is not None
    assert text_content(res2.assistant_message) == "fallback text"
    assert res2.assistant_message.tool_calls == ()


async def test_durable_multi_pending_batch_resume(tmp_path: Path) -> None:
    async with SqliteSessionStore(tmp_path / "multi.db") as store:
        channel = DurableInteractionChannel(store)

        @tool
        async def act(tag: str) -> str:
            return f"acted:{tag}"

        class _AskAll:
            async def authorize(self, call: ToolCall, ctx: ToolContext):
                return Ask(
                    InteractionRequest(
                        kind="tool_approval", payload={"tag": call.arguments["tag"]}
                    )
                )

        model = FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(id="c1", name="act", arguments={"tag": "first"}),
                        ToolCall(id="c2", name="act", arguments={"tag": "second"}),
                    )
                ),
                ScriptedTurn(text="Both done!"),
            ]
        )
        runner = AgentRunner(
            model=model,
            store=store,
            tools=[act],
            authorizer=_AskAll(),
            interaction=channel,
        )

        r1 = await runner.run_to_completion("t-mp", "run both")
        assert r1.paused is not None
        pendings = await store.list_pending("t-mp")
        assert len(pendings) == 2
        p1, p2 = pendings[0], pendings[1]

        # Resume first -> still paused waiting for second.
        ev1 = [
            ev
            async for ev in runner.resume(
                "t-mp",
                p1.interaction_id,
                InteractionResponse(
                    interaction_id=p1.interaction_id, decision="approve"
                ),
            )
        ]
        assert any(
            isinstance(e, RunPausedEvent)
            and e.pending.interaction_id == p2.interaction_id
            for e in ev1
        )
        assert len(await store.list_pending("t-mp")) == 1

        # Resume second -> both tool results persisted in order, model finishes.
        ev2 = [
            ev
            async for ev in runner.resume(
                "t-mp",
                p2.interaction_id,
                InteractionResponse(
                    interaction_id=p2.interaction_id, decision="approve"
                ),
            )
        ]
        done = [e for e in ev2 if isinstance(e, TurnEndEvent)]
        assert len(done) == 1
        assert done[0].assistant_message is not None
        assert text_content(done[0].assistant_message) == "Both done!"
        assert await store.list_pending("t-mp") == []
        stored = await store.get_messages("t-mp")
        tool_msgs = [
            s.message for s in stored if isinstance(s.message, ToolResultMessage)
        ]
        assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
        assert [text_content(m) for m in tool_msgs] == ["acted:first", "acted:second"]


async def test_hooks_stop_pullback_pretool_deny_and_submit_block() -> None:
    hooks = HookRegistry()
    pulled = {"done": False}

    def stop_hook(ctx: HookContext):
        if not pulled["done"]:
            pulled["done"] = True
            return HookAdditionalContext(text="Please double check your answer.")
        return None

    hooks.register("Stop", stop_hook)
    hooks.register(
        "PreToolUse", lambda ctx: HookBlock(reason="forbidden"), matcher="secret_tool"
    )

    @tool
    def secret_tool() -> str:
        return "leaked"

    model = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="c1", name="secret_tool"),)),
            ScriptedTurn(text="draft"),
            ScriptedTurn(text="verified final"),
        ]
    )
    runner = AgentRunner(model=model, tools=[secret_tool], hooks=hooks)
    res = await runner.run_to_completion("t-hooks", "go")
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "verified final"
    # Stop hook additional context is wrapped in <system-reminder> by default.
    stop_injected = text_content(model.requests[2].messages[-1], include_injected=True)
    assert stop_injected.startswith("<system-reminder>")
    assert "Please double check your answer." in stop_injected

    # UserPromptSubmit block stops immediately without calling the model.
    block_hooks = HookRegistry()
    block_hooks.register("UserPromptSubmit", lambda ctx: HookBlock(reason="blocked"))
    model_unused = FakeModelClient([])
    runner_b = AgentRunner(model=model_unused, hooks=block_hooks)
    res_b = await runner_b.run_to_completion("t-blk", "nope")
    assert res_b.assistant_message is None
    assert len(model_unused.requests) == 0


async def test_inbox_interjection_drain_and_cancel_recovery() -> None:
    inbox = Inbox()
    drain = DrainToken()

    @tool
    def step_tool() -> str:
        inbox.push("Wait, also include X")
        return "step-done"

    model = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="c1", name="step_tool"),)),
            ScriptedTurn(text="Included X!"),
        ]
    )
    store = InMemorySessionStore()
    runner = AgentRunner(model=model, store=store, tools=[step_tool])
    res = await runner.run_to_completion(
        "t-inb", "start", context=RunContext(inbox=inbox)
    )
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "Included X!"
    # The interjection was delivered to the second model call and emitted InterjectionEvent.
    assert any(
        text_content(m) == "Wait, also include X" for m in model.requests[1].messages
    )
    interj_events = [e for e in res.events if isinstance(e, InterjectionEvent)]
    assert len(interj_events) == 1
    assert [text_content(m) for m in interj_events[0].messages] == [
        "Wait, also include X"
    ]

    # Drain stops before next model call cleanly.
    drain.request_drain("server_restart")
    model_drain = FakeModelClient([ScriptedTurn(text="never reached")])
    runner_d = AgentRunner(model=model_drain)
    res_d = await runner_d.run_to_completion(
        "t-dr", "hi", context=RunContext(drain_token=drain)
    )
    assert res_d.drained is True
    assert len(model_drain.requests) == 0

    # Stale dangling tool_call is automatically repaired on next turn.
    store_rec = InMemorySessionStore()
    await store_rec.append_messages(
        "t-rec",
        [
            AssistantMessage(
                tool_calls=(ToolCall(id="c_stale", name="bash"),),
                finish_reason="tool_calls",
            )
        ],
    )
    model_rec = FakeModelClient([ScriptedTurn(text="recovered ok")])
    runner_rec = AgentRunner(model=model_rec, store=store_rec)
    res_rec = await runner_rec.run_to_completion("t-rec", "continue")
    assert res_rec.assistant_message is not None
    assert text_content(res_rec.assistant_message) == "recovered ok"
    # Verify synthetic recovery ToolResultMessage precedes the new user message.
    sent = model_rec.requests[0].messages
    assert isinstance(sent[1], ToolResultMessage)
    assert sent[1].tool_call_id == "c_stale"
    assert sent[1].is_error is True


async def test_cancel_mid_stream_persists_partial_reply() -> None:
    store = InMemorySessionStore()

    class _SlowModel(FakeModelClient):
        async def stream(self, request):
            yield TextDeltaEvent(delta="partial ")
            yield TextDeltaEvent(delta="text")
            await asyncio.sleep(10)

    runner = AgentRunner(model=_SlowModel(), store=store)

    async def _consume():
        async for _ in runner.run("t-cancel", "go"):
            pass

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    msgs = await store.get_messages("t-cancel")
    assert len(msgs) == 2
    last = msgs[-1].message
    assert isinstance(last, AssistantMessage)
    assert last.interrupted is True
    assert text_content(last) == "partial text"


async def test_deny_authorizer_skips_execution() -> None:
    called = False

    @tool
    def danger() -> str:
        nonlocal called
        called = True
        return "boom"

    class _DenyAll:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            return Deny("policy rejected")

    model = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="c1", name="danger"),)),
            ScriptedTurn(text="understood"),
        ]
    )
    runner = AgentRunner(model=model, tools=[danger], authorizer=_DenyAll())
    res = await runner.run_to_completion("t-deny", "do it")
    assert called is False
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "understood"


async def test_ptl_rebuild_preserves_workspace_and_output_retry_does_not_leak() -> None:
    hooks = HookRegistry()
    hooks.register(
        ("UserPromptSubmit", "Compact"),
        lambda ctx: HookAdditionalContext(
            f"workspace: {ctx.workspace}", tag="env", key="env"
        ),
    )

    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(error=PromptTooLongError("too long")),
            ScriptedTurn(text="Compacted r1."),
            ScriptedTurn(
                text="half",
                tool_calls=(ToolCall(id="c_cut", name="write"),),
                finish_reason="length",
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="", name="bad"),), finish_reason="tool_calls"
            ),
            ScriptedTurn(text="clean final"),
        ],
        context_window=200_000,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        hooks=hooks,
        compactor=Compactor(threshold=0.8),
        config=RunnerConfig(tool_truncation_prompt="LIMIT_REMINDER"),
    )
    await runner.run_to_completion(
        "t-re", "u1", context=RunContext(workspace="/repo/chrysa")
    )
    # Second run omits context: workspace must be automatically restored from SessionRecord.
    r2 = await runner.run_to_completion("t-re", "u2")
    assert r2.assistant_message is not None
    assert text_content(r2.assistant_message) == "clean final"

    assert len(model.requests[3].messages) == 1
    carrier = model.requests[3].messages[0]
    assert isinstance(carrier, UserMessage)
    carrier_wire = text_content(carrier, include_injected=True)
    assert "workspace: /repo/chrysa" in carrier_wire
    assert "<compact>" in carrier_wire
    assert carrier_wire.index("<env>") < carrier_wire.index("<compact>")

    assert "LIMIT_REMINDER" in text_content(
        model.requests[4].messages[-1], include_injected=True
    )
    assert "LIMIT_REMINDER" not in text_content(
        model.requests[5].messages[-1], include_injected=True
    )


async def test_resume_notifies_observer_and_truncates_large_answer() -> None:
    ended: list[str] = []

    class _Obs(NullObserver):
        async def on_tool_end(
            self, session_id: str, call: ToolCall, result: ToolResultMessage
        ) -> None:
            ended.append(f"{call.id}:{result.meta.get('truncated', False)}")

    store = InMemorySessionStore()

    @tool
    async def ask_user(q: str, ctx: ToolContext) -> str:
        assert ctx.request_interaction is not None
        reply = await ctx.request_interaction(
            InteractionRequest(kind="ask", payload={"q": q})
        )
        return (
            "" if isinstance(reply, PauseSignal) else str(reply.data.get("answer", ""))
        )

    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c_ask", name="ask_user", arguments={"q": "big?"}),
                )
            ),
            ScriptedTurn(text="got it"),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[ask_user],
        interaction="durable",
        observer=_Obs(),
        config=RunnerConfig(tool_max_bytes=120),
    )
    r1 = await runner.run_to_completion("t-res-obs", "ask me")
    assert r1.paused is not None
    _ = [
        ev
        async for ev in runner.resume(
            "t-res-obs",
            r1.paused.interaction_id,
            InteractionResponse(
                interaction_id=r1.paused.interaction_id,
                decision="answer",
                data={"answer": "A" * 500},
            ),
        )
    ]
    assert ended == ["c_ask:True"]


async def test_inprocess_rejection_and_stop_turn_semantics() -> None:
    executed: list[str] = []

    @tool
    async def safe_tool() -> str:
        executed.append("safe")
        return "safe-ok"

    @tool
    async def guarded_tool() -> str:
        executed.append("guarded")
        return "guarded-ok"

    @tool
    async def ask_tool(ctx: ToolContext) -> str:
        assert ctx.request_interaction is not None
        reply = await ctx.request_interaction(
            InteractionRequest(kind="ask", payload={"q": "proceed?"})
        )
        return "" if isinstance(reply, PauseSignal) else reply.decision

    class _Auth:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            if call.name == "guarded_tool":
                return Ask(InteractionRequest(kind="tool_approval"))
            return Allow()

    # 1. Single guarded call rejected by user -> ends turn without re-invoking model.
    ch1 = InProcessInteractionChannel()
    m1 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="g1", name="guarded_tool", arguments={}),)
            ),
            ScriptedTurn(text="should not run"),
        ]
    )
    r1 = AgentRunner(m1, tools=[guarded_tool], authorizer=_Auth(), interaction=ch1)
    evs1: list[object] = []

    async def _run1() -> None:
        async for ev in r1.run("t-rej-only", "run guarded"):
            evs1.append(ev)
            if isinstance(ev, InteractionRequestedEvent):
                ch1.resolve(
                    InteractionResponse(
                        interaction_id=ev.pending.interaction_id, decision="reject"
                    )
                )

    await _run1()
    assert len(m1.requests) == 1
    assert any(isinstance(e, TurnEndEvent) for e in evs1)
    assert executed == []

    # 2. Mixed batch [guarded, safe]: rejecting guarded (stop=False) still lets safe run
    #    and sends both results back to the model in call order.
    ch2 = InProcessInteractionChannel()
    m2 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="g2", name="guarded_tool", arguments={}),
                    ToolCall(id="s2", name="safe_tool", arguments={}),
                )
            ),
            ScriptedTurn(text="continued after mixed batch"),
        ]
    )
    r2 = AgentRunner(
        m2, tools=[guarded_tool, safe_tool], authorizer=_Auth(), interaction=ch2
    )
    evs2: list[object] = []

    async for ev in r2.run("t-rej-mixed", "run both"):
        evs2.append(ev)
        if isinstance(ev, InteractionRequestedEvent):
            ch2.resolve(
                InteractionResponse(
                    interaction_id=ev.pending.interaction_id, decision="reject"
                )
            )

    assert executed == ["safe"]
    assert len(m2.requests) == 2
    end2 = next(e for e in evs2 if isinstance(e, TurnEndEvent))
    assert end2.assistant_message is not None
    assert text_content(end2.assistant_message) == "continued after mixed batch"
    tool_ids2 = [
        m.tool_call_id
        for m in m2.requests[1].messages
        if isinstance(m, ToolResultMessage)
    ]
    assert tool_ids2 == ["g2", "s2"]

    # 3. Mixed batch with cancel_all() (stop=True) halts the turn even though safe ran.
    executed.clear()
    ch3 = InProcessInteractionChannel()
    m3 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="g3", name="guarded_tool", arguments={}),
                    ToolCall(id="s3", name="safe_tool", arguments={}),
                )
            ),
            ScriptedTurn(text="should not run"),
        ]
    )
    r3 = AgentRunner(
        m3, tools=[guarded_tool, safe_tool], authorizer=_Auth(), interaction=ch3
    )
    evs3: list[object] = []

    async for ev in r3.run("t-stop-mixed", "run both"):
        evs3.append(ev)
        if isinstance(ev, InteractionRequestedEvent):
            ch3.cancel_all()

    assert executed == ["safe"]
    assert len(m3.requests) == 1
    assert any(isinstance(e, TurnEndEvent) for e in evs3)
    stored3 = [
        s.message
        for s in await r3.store.get_messages("t-stop-mixed")
        if isinstance(s.message, ToolResultMessage)
    ]
    assert [m.tool_call_id for m in stored3] == ["g3", "s3"]

    # 4. Tool-stage interaction cancelled via cancel_all() halts turn cleanly.
    ch4 = InProcessInteractionChannel()
    m4 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="a1", name="ask_tool", arguments={}),)
            ),
            ScriptedTurn(text="should not run"),
        ]
    )
    r4 = AgentRunner(m4, tools=[ask_tool], interaction=ch4)
    evs4: list[object] = []
    async for ev in r4.run("t-stop-ask", "ask"):
        evs4.append(ev)
        if isinstance(ev, InteractionRequestedEvent):
            ch4.cancel_all()
    assert len(m4.requests) == 1
    assert any(isinstance(e, TurnEndEvent) for e in evs4)


async def test_durable_resume_stop_clears_pending_and_fills_dangling() -> None:
    store = InMemorySessionStore()
    channel = DurableInteractionChannel(store)

    @tool
    def op(x: int) -> str:
        return str(x)

    class _AskAll:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            return Ask(
                InteractionRequest(kind="tool_approval", payload={"id": call.id})
            )

    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c1", name="op", arguments={"x": 1}),
                    ToolCall(id="c2", name="op", arguments={"x": 2}),
                )
            ),
            ScriptedTurn(text="should not run"),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[op],
        authorizer=_AskAll(),
        interaction=channel,
    )
    r1 = await runner.run_to_completion("t-dur-stop", "run ops")
    assert r1.paused is not None
    assert len(await store.list_pending("t-dur-stop")) == 2

    res = await runner.resume_to_completion(
        "t-dur-stop",
        r1.paused.interaction_id,
        InteractionResponse(
            interaction_id=r1.paused.interaction_id,
            decision="cancel",
            data={"reason": "User stopped turn."},
            stop=True,
        ),
    )
    assert res.paused is None
    assert len(model.requests) == 1
    assert await store.list_pending("t-dur-stop") == []
    assert any(isinstance(e, TurnEndEvent) for e in res.events)
    tool_msgs = [
        s.message
        for s in await store.get_messages("t-dur-stop")
        if isinstance(s.message, ToolResultMessage)
    ]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert all(m.is_error for m in tool_msgs)
    assert text_content(tool_msgs[0]) == "User stopped turn."


async def test_transient_stream_error_retries_without_duplicating_user_message() -> (
    None
):
    from chrysa.llm.base import (
        BaseModelClient,
        ModelCompletedEvent,
        TransientModelError,
    )

    class _TransientOnce(BaseModelClient):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def origin(self) -> tuple[str, ...]:
            return ("fake", "transient")

        async def stream(self, request):
            self.calls += 1
            if self.calls == 1:
                raise TransientModelError("reset", code="ReadError")
            yield TextDeltaEvent(delta="ok")
            yield ModelCompletedEvent(
                message=AssistantMessage(content=(TextBlock("ok"),), origin=self.origin)
            )

    model = _TransientOnce()
    runner = AgentRunner(
        model=model,
        config=RunnerConfig(max_retries=2, retry_delay=0.0),
    )
    res = await runner.run_to_completion("t-transient", "hello")
    assert model.calls == 2
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "ok"
    user_msgs = [
        s.message
        for s in await runner.store.get_messages("t-transient")
        if isinstance(s.message, UserMessage)
    ]
    assert len(user_msgs) == 1
    assert any(
        isinstance(e, TurnRollbackEvent) and e.reason == "transient_error"
        for e in res.events
    )


async def test_run_accepts_batch_user_messages() -> None:
    model = FakeModelClient([ScriptedTurn(text="seen both")])
    runner = AgentRunner(model=model)
    m1 = UserMessage.from_content("first", id="u1")
    m2 = UserMessage.from_content("second", id="u2")
    res = await runner.run_to_completion("t-batch", [m1, m2])
    assert len(model.requests) == 1
    sent_users = [m for m in model.requests[0].messages if isinstance(m, UserMessage)]
    assert [m.id for m in sent_users] == ["u1", "u2"]
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "seen both"


async def test_batch_tool_approvals_merges_and_applies_per_call_decisions() -> None:
    executed: list[str] = []

    @tool
    def run_cmd(cmd: str) -> str:
        executed.append(cmd)
        return f"ran:{cmd}"

    @tool
    def safe_read(path: str) -> str:
        executed.append(f"read:{path}")
        return f"content:{path}"

    class _Auth:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            if call.name == "safe_read":
                return Allow()
            return Ask(
                InteractionRequest(
                    kind="tool_approval",
                    payload={
                        "type": "tool_approval",
                        "tool_calls": [
                            {"id": call.id, "name": call.name, "args": call.arguments}
                        ],
                    },
                )
            )

    channel = InProcessInteractionChannel()
    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c1", name="run_cmd", arguments={"cmd": "a"}),
                    ToolCall(id="c2", name="safe_read", arguments={"path": "x"}),
                    ToolCall(id="c3", name="run_cmd", arguments={"cmd": "b"}),
                )
            ),
            ScriptedTurn(text="done"),
        ]
    )
    runner = AgentRunner(
        model=model,
        tools=[run_cmd, safe_read],
        authorizer=_Auth(),
        interaction=channel,
        config=RunnerConfig(batch_tool_approvals=True),
    )

    seen_requests: list[PendingInteraction] = []
    async for ev in runner.run("t-batch-appr", "run three"):
        if isinstance(ev, InteractionRequestedEvent):
            seen_requests.append(ev.pending)
            channel.resolve(
                InteractionResponse(
                    interaction_id=ev.pending.interaction_id,
                    decision="approve",
                    data={"decisions": ["approve", "reject"], "reason": "no b"},
                )
            )

    assert len(seen_requests) == 1
    assert [tc["id"] for tc in seen_requests[0].request.payload["tool_calls"]] == [
        "c1",
        "c3",
    ]
    assert set(executed) == {"read:x", "a"}
    tool_msgs = [
        s.message
        for s in await runner.store.get_messages("t-batch-appr")
        if isinstance(s.message, ToolResultMessage)
    ]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2", "c3"]
    assert tool_msgs[0].is_error is False
    assert tool_msgs[1].is_error is False
    assert tool_msgs[2].is_error is True and "no b" in text_content(tool_msgs[2])


async def test_stop_hook_active_flag_and_run_none_continuation() -> None:
    seen_flags: list[bool] = []
    hooks = HookRegistry()

    def _stop(ctx: HookContext):
        seen_flags.append(bool(ctx.payload.get("stop_hook_active")))
        if not ctx.payload.get("stop_hook_active"):
            return HookBlock(reason="keep going once")
        return None

    hooks.register("Stop", CallableHook(_stop))
    model = FakeModelClient(
        [
            ScriptedTurn(text="draft"),
            ScriptedTurn(text="final"),
            ScriptedTurn(text="cont"),
        ]
    )
    runner = AgentRunner(model=model, hooks=hooks)
    res = await runner.run_to_completion("t-stop-flag", "hi")
    assert seen_flags == [False, True]
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "final"

    # run(session_id, None) continues from persisted history without adding a duplicate UserMessage.
    plain_runner = AgentRunner(
        model=FakeModelClient([ScriptedTurn(text="cont")]), store=runner.store
    )
    before_users = [
        s.message
        for s in await runner.store.get_messages("t-stop-flag")
        if isinstance(s.message, UserMessage)
    ]
    events = [e async for e in plain_runner.run("t-stop-flag", None)]
    after_users = [
        s.message
        for s in await runner.store.get_messages("t-stop-flag")
        if isinstance(s.message, UserMessage)
    ]
    assert len(after_users) == len(before_users)
    assert any(isinstance(e, TurnEndEvent) for e in events)


async def test_mid_loop_proactive_compaction_and_second_trigger() -> None:
    store = InMemorySessionStore()

    @tool
    def step(n: int) -> str:
        return f"step-{n}-ok"

    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="c1", name="step", arguments={"n": 1}),),
                usage=Usage(input_tokens=10, output_tokens=5),
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c2", name="step", arguments={"n": 2}),),
                usage=Usage(input_tokens=60, output_tokens=5),
            ),
            ScriptedTurn(text="Summary after step 2."),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c3", name="step", arguments={"n": 3}),),
                usage=Usage(input_tokens=15, output_tokens=5),
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c4", name="step", arguments={"n": 4}),),
                usage=Usage(input_tokens=65, output_tokens=5),
            ),
            ScriptedTurn(text="Summary after step 4."),
            ScriptedTurn(
                text="all done", usage=Usage(input_tokens=20, output_tokens=5)
            ),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[step],
        compactor=Compactor(threshold=0.5),
    )

    res = await runner.run_to_completion("t-mid-loop", "run all steps")
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "all done"

    compact_starts = [e for e in res.events if isinstance(e, CompactStartEvent)]
    compacted_events = [e for e in res.events if isinstance(e, CompactedEvent)]
    assert len(compact_starts) == 2
    assert all(e.force is False for e in compact_starts)
    assert len(compacted_events) == 2

    req_after_first = model.requests[3].messages
    assert len(req_after_first) == 1
    assert "Summary after step 2." in text_content(
        req_after_first[0], include_injected=True
    )

    req_after_second = model.requests[6].messages
    assert len(req_after_second) == 1
    assert "Summary after step 4." in text_content(
        req_after_second[0], include_injected=True
    )


async def test_compaction_retries_transient_error() -> None:
    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=60, output_tokens=5)),
            ScriptedTurn(error=TransientModelError("temporary 503")),
            ScriptedTurn(text="Recovered compact summary."),
            ScriptedTurn(text="r2"),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        compactor=Compactor(threshold=0.5),
        config=RunnerConfig(max_retries=1, retry_delay=0.0),
    )
    await runner.run_to_completion("t-retry-cmp", "u1")
    res = await runner.run_to_completion("t-retry-cmp", "u2")
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "r2"
    assert any(isinstance(e, CompactedEvent) for e in res.events)
    assert "Recovered compact summary." in text_content(
        model.requests[-1].messages[0], include_injected=True
    )
    assert text_content(model.requests[-1].messages[1]) == "u2"


async def test_resume_triggers_proactive_compaction_before_next_model_call() -> None:
    store = InMemorySessionStore()

    @tool
    async def ask_user(q: str, ctx: ToolContext) -> str:
        assert ctx.request_interaction is not None
        await ctx.request_interaction(
            InteractionRequest(kind="question", payload={"q": q})
        )
        return "unreachable"

    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c1", name="ask_user", arguments={"q": "confirm?"}),
                ),
                usage=Usage(input_tokens=55, output_tokens=5),
            ),
            ScriptedTurn(text="Summary on resume."),
            ScriptedTurn(text="resumed done"),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[ask_user],
        interaction="durable",
        compactor=Compactor(threshold=0.5),
    )

    await runner.run_to_completion("t-resume-cmp", "u1")
    paused = await runner.run_to_completion("t-resume-cmp", "u2")
    assert paused.paused is not None

    resumed = await runner.resume_to_completion(
        "t-resume-cmp",
        paused.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused.paused.interaction_id,
            decision="submit",
            data={"answer": "yes"},
        ),
    )
    assert resumed.assistant_message is not None
    assert text_content(resumed.assistant_message) == "resumed done"
    assert any(
        isinstance(e, CompactStartEvent) and e.force is False for e in resumed.events
    )
    assert any(isinstance(e, CompactedEvent) for e in resumed.events)
    assert text_content(
        model.requests[-1].messages[0], include_injected=True
    ).startswith("<compact>")


async def test_compaction_persists_latest_state_before_summary_and_survives_resume() -> (
    None
):
    store = InMemorySessionStore()
    state = {"memory": "v1: initial"}
    hooks = HookRegistry()

    @hooks.on("UserPromptSubmit", "Compact")
    async def _env(ctx: HookContext):
        return HookAdditionalContext("workspace: /proj", tag="env", key="env")

    @hooks.on("UserPromptSubmit", "Compact")
    async def _mem(ctx: HookContext):
        return HookAdditionalContext(state["memory"], tag="memory", key="memory")

    @tool
    async def ask_user(q: str, ctx: ToolContext) -> str:
        assert ctx.request_interaction is not None
        await ctx.request_interaction(
            InteractionRequest(kind="question", payload={"q": q})
        )
        return "unreachable"

    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=60, output_tokens=5)),
            ScriptedTurn(text="Compacted summary."),
            ScriptedTurn(
                tool_calls=(
                    ToolCall(id="c1", name="ask_user", arguments={"q": "ok?"}),
                ),
                usage=Usage(input_tokens=15, output_tokens=5),
            ),
            ScriptedTurn(text="done", usage=Usage(input_tokens=20, output_tokens=5)),
            ScriptedTurn(text="next turn done"),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[ask_user],
        interaction="durable",
        hooks=hooks,
        compactor=Compactor(threshold=0.5),
    )

    await runner.run_to_completion("t-state-persist", "start")
    state["memory"] = "v2: updated before compact"
    paused = await runner.run_to_completion("t-state-persist", "continue")
    assert paused.paused is not None

    post_compact_msgs = model.requests[2].messages
    assert len(post_compact_msgs) == 2
    carrier_wire = text_content(post_compact_msgs[0], include_injected=True)
    assert "<env>\nworkspace: /proj\n</env>" in carrier_wire
    assert "<memory>\nv2: updated before compact\n</memory>" in carrier_wire
    assert "v1: initial" not in carrier_wire
    assert "<compact>" in carrier_wire
    assert carrier_wire.index("<env>") < carrier_wire.index("<memory>")
    assert carrier_wire.index("<memory>") < carrier_wire.index("<compact>")
    assert text_content(post_compact_msgs[1], include_injected=True) == "continue"

    resumed = await runner.resume_to_completion(
        "t-state-persist",
        paused.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused.paused.interaction_id,
            decision="submit",
            data={"answer": "yes"},
        ),
    )
    assert resumed.assistant_message is not None
    assert text_content(resumed.assistant_message) == "done"
    resumed_carrier_wire = text_content(
        model.requests[3].messages[0], include_injected=True
    )
    assert "<memory>\nv2: updated before compact\n</memory>" in resumed_carrier_wire
    assert resumed_carrier_wire.index("<memory>") < resumed_carrier_wire.index(
        "<compact>"
    )

    r_next = await runner.run_to_completion("t-state-persist", "follow up")
    assert r_next.assistant_message is not None
    assert (
        text_content(model.requests[4].messages[-1], include_injected=True)
        == "follow up"
    )


async def test_pre_append_compaction_counts_injected_user_message() -> None:
    store = InMemorySessionStore()
    state = {"memory": "short", "oneshot": False}
    hooks = HookRegistry()

    @hooks.on("UserPromptSubmit", "Compact")
    async def _mem(ctx: HookContext):
        return HookAdditionalContext(state["memory"], tag="memory", key="memory")

    @hooks.on("UserPromptSubmit")
    def _once(ctx: HookContext):
        return HookAdditionalContext("ONE_SHOT") if state["oneshot"] else None

    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=30, output_tokens=5)),
            ScriptedTurn(text="Compacted turn 1."),
            ScriptedTurn(text="r2"),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        hooks=hooks,
        compactor=Compactor(threshold=0.5),
    )

    await runner.run_to_completion("t-pending-size", "u1")
    # Prior history is 35 tokens (< 50), but updated injected memory pushes
    # old history + injected user message over the 50-token threshold.
    state["memory"] = "x" * 90
    state["oneshot"] = True
    res = await runner.run_to_completion("t-pending-size", "u2")
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "r2"
    assert any(isinstance(e, CompactedEvent) for e in res.events)

    sent = model.requests[2].messages
    assert len(sent) == 2
    assert "<memory>\n" + ("x" * 90) + "\n</memory>" in text_content(
        sent[0], include_injected=True
    )
    assert "<compact>" in text_content(sent[0], include_injected=True)
    user_wire = text_content(sent[1], include_injected=True)
    assert "<memory>" not in user_wire
    assert "ONE_SHOT" in user_wire
    assert text_content(sent[1]) == "u2"

    active = await store.load_active_context("t-pending-size")
    assert active.compaction is not None
    assert active.compaction.up_to_seq == 2
    assert [s.seq for s in active.tail] == [3, 4]
    assert text_content(active.tail[0].message) == "u2"


def test_runner_config_defaults_and_validation() -> None:
    cfg = RunnerConfig()
    assert cfg.max_iterations == 500
    assert cfg.max_retries == 3
    assert cfg.retry_delay == 1.0
    assert cfg.retry_max_delay == 30.0
    assert cfg.max_tool_concurrency == 8

    for bad_kwargs in (
        {"max_iterations": 0},
        {"max_retries": -1},
        {"retry_delay": -0.1},
        {"retry_max_delay": -1.0},
        {"max_tool_concurrency": 0},
        {"max_tool_concurrency": -2},
    ):
        with pytest.raises(ValueError):
            RunnerConfig(**bad_kwargs)  # type: ignore[arg-type]


async def test_runner_override_and_workspace_persistence() -> None:
    @tool
    def read_file() -> str:
        return "read-ok"

    @tool
    def write_file() -> str:
        return "write-ok"

    seen_events: list[str] = []

    class _Obs(NullObserver):
        def __init__(self, tag: str) -> None:
            self._tag = tag

        async def on_model_start(self, session_id: str, request) -> None:
            seen_events.append(f"{self._tag}:{session_id}")

    store = InMemorySessionStore()
    hooks = HookRegistry()
    seen_workspaces: list[tuple[str, str]] = []

    @hooks.on("SessionStart", "UserPromptSubmit", "Compact", "Stop")
    def _track_ws(ctx: HookContext):
        seen_workspaces.append((ctx.event, ctx.workspace))
        return None

    m_base = FakeModelClient(
        [
            ScriptedTurn(text="base-1"),
            ScriptedTurn(text="compact-summary"),
            ScriptedTurn(text="override-2"),
        ],
        max_tokens=4096,
        context_window=100_000,
    )
    base_runner = AgentRunner(
        m_base,
        system_prompt="BASE_SYS",
        tools=[read_file, write_file],
        store=store,
        hooks=hooks,
        compactor=Compactor(threshold=0.8),
        interaction="durable",
        observer=[_Obs("o1"), _Obs("o2")],
    )

    await base_runner.run_to_completion(
        "s-ov", "hello", context=RunContext(workspace="/ws/one")
    )
    assert [t.name for t in m_base.requests[0].tools] == ["read_file", "write_file"]
    assert m_base.requests[0].system_prompt == "BASE_SYS"
    assert m_base.requests[0].max_tokens == 4096
    assert seen_events == ["o1:s-ov", "o2:s-ov"]

    await base_runner.compact("s-ov")

    readonly = base_runner.override(
        model=m_base.with_options(max_tokens=1024),
        system_prompt=None,
        tools=base_runner.tools.filter(enabled=("read_file",)),
    )
    assert base_runner.system_prompt == "BASE_SYS"
    await readonly.run_to_completion("s-ov", "check")
    assert m_base.requests[2].system_prompt is None
    assert m_base.requests[2].max_tokens == 1024
    assert [t.name for t in m_base.requests[2].tools] == ["read_file"]
    assert seen_workspaces == [
        ("SessionStart", "/ws/one"),
        ("UserPromptSubmit", "/ws/one"),
        ("Stop", "/ws/one"),
        ("Compact", "/ws/one"),
        ("UserPromptSubmit", "/ws/one"),
        ("Stop", "/ws/one"),
    ]

    other_store = InMemorySessionStore()
    rebound = base_runner.override(store=other_store)
    assert isinstance(rebound.interaction, DurableInteractionChannel)
    assert rebound.interaction._store is other_store

    block_hooks = HookRegistry()
    block_hooks.register("UserPromptSubmit", lambda ctx: HookBlock("denied"))
    blocked_runner = base_runner.override(hooks=block_hooks)
    await blocked_runner.run_to_completion(
        "s-ov", "blocked-turn", context=RunContext(workspace="/ws/must-not-persist")
    )
    saved_session = await store.get_session("s-ov")
    assert saved_session is not None and saved_session.workspace == "/ws/one"


async def test_store_session_lock_across_runners_pause_resume_and_compact() -> None:
    store = InMemorySessionStore()
    channel = DurableInteractionChannel(store)
    in_model = asyncio.Event()
    proceed = asyncio.Event()

    class _GateModel(BaseModelClient):
        @property
        def origin(self) -> tuple[str, ...]:
            return ("fake", "gate")

        async def stream(self, request):
            in_model.set()
            await proceed.wait()
            yield ModelCompletedEvent(message=AssistantMessage.from_content("ok"))

    r1 = AgentRunner(model=_GateModel(), store=store)
    r2 = AgentRunner(
        model=FakeModelClient([ScriptedTurn(text="other")]),
        store=store,
        compactor=Compactor(threshold=0.5),
    )

    task = asyncio.create_task(r1.run_to_completion("same-sid", "first"))
    await in_model.wait()
    with pytest.raises(SessionBusyError):
        await r2.run_to_completion("same-sid", "conflict")
    with pytest.raises(SessionBusyError):
        await r2.compact("same-sid")
    assert (await r2.run_to_completion("other-sid", "no conflict")).assistant_message

    proceed.set()
    await task

    @tool
    def danger() -> str:
        return "ran"

    class _AskAuth:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            return Ask(InteractionRequest(kind="tool_approval"))

    r_pause = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(tool_calls=(ToolCall(id="c1", name="danger"),)),
                ScriptedTurn(text="resumed ok"),
            ]
        ),
        store=store,
        tools=[danger],
        authorizer=_AskAuth(),
        interaction=channel,
    )
    paused = await r_pause.run_to_completion("pause-sid", "go")
    assert paused.paused is not None
    resumed = await r_pause.resume_to_completion(
        "pause-sid",
        paused.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused.paused.interaction_id, decision="approve"
        ),
    )
    assert (
        resumed.assistant_message
        and text_content(resumed.assistant_message) == "resumed ok"
    )

    q_store = InMemorySessionStore(session_lock=InProcessSessionLock(wait=True))
    q_runner = AgentRunner(
        model=FakeModelClient(
            [ScriptedTurn(text="first"), ScriptedTurn(text="second")]
        ),
        store=q_store,
    )
    out1, out2 = await asyncio.gather(
        q_runner.run_to_completion("q-sid", "m1"),
        q_runner.run_to_completion("q-sid", "m2"),
    )
    assert out1.assistant_message and out2.assistant_message
    assert len(await q_store.get_messages("q-sid")) == 4


async def test_rate_limit_backoff_and_retry_after_cap_abort() -> None:
    model_ok = FakeModelClient(
        [
            ScriptedTurn(
                error=RateLimitError(
                    "429 slow down", code="rate_limit", retry_after=0.01
                )
            ),
            ScriptedTurn(
                error=TransientModelError("502 gateway", code="upstream_error")
            ),
            ScriptedTurn(text="recovered"),
        ]
    )
    res = await AgentRunner(
        model=model_ok,
        config=RunnerConfig(max_retries=3, retry_delay=0.02, retry_max_delay=0.05),
    ).run_to_completion("t-rl-ok", "hi")
    assert res.assistant_message and text_content(res.assistant_message) == "recovered"
    rollbacks = [e for e in res.events if isinstance(e, TurnRollbackEvent)]
    assert [r.reason for r in rollbacks] == ["rate_limit", "transient_error"]
    assert rollbacks[0].attempt == 1 and rollbacks[0].delay == 0.01
    assert rollbacks[1].attempt == 2 and 0.02 <= rollbacks[1].delay <= 0.04

    model_too_long = FakeModelClient(
        [
            ScriptedTurn(
                error=RateLimitError(
                    "come back in 2m", code="rate_limit", retry_after=120.0
                )
            ),
            ScriptedTurn(text="must not be called"),
        ]
    )
    runner_cap = AgentRunner(
        model=model_too_long,
        config=RunnerConfig(max_retries=3, retry_max_delay=5.0),
    )
    with pytest.raises(RateLimitError):
        await runner_cap.run_to_completion("t-rl-abort", "hi")
    assert len(model_too_long.requests) == 1


async def test_max_tool_concurrency_excludes_approval_and_orders_start_events() -> None:
    active = 0
    peak = 0
    started_order: list[str] = []
    allow_finished = asyncio.Event()
    channel = InProcessInteractionChannel()

    class _Obs(NullObserver):
        async def on_tool_start(self, session_id: str, call: ToolCall) -> None:
            started_order.append(f"obs:{call.id}")

    @tool
    async def work(tag: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        if tag == "allowed":
            allow_finished.set()
        return f"done:{tag}"

    m_cap = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=tuple(
                    ToolCall(id=f"c{i}", name="work", arguments={"tag": f"t{i}"})
                    for i in range(6)
                )
            ),
            ScriptedTurn(text="all 6 done"),
        ]
    )
    res_cap = await AgentRunner(
        model=m_cap,
        tools=[work],
        observer=_Obs(),
        config=RunnerConfig(max_tool_concurrency=2),
    ).run_to_completion("t-sem", "fanout")
    assert peak == 2
    assert len([e for e in res_cap.events if isinstance(e, ToolCallStartEvent)]) == 6
    assert len(started_order) == 6

    class _AskFirst:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            if call.arguments.get("tag") == "needs_approval":
                return Ask(InteractionRequest(kind="tool_approval"))
            return Allow()

    r_appr = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(
                            id="c_ask", name="work", arguments={"tag": "needs_approval"}
                        ),
                        ToolCall(id="c_ok", name="work", arguments={"tag": "allowed"}),
                    )
                ),
                ScriptedTurn(text="both finished"),
            ]
        ),
        tools=[work],
        authorizer=_AskFirst(),
        interaction=channel,
        config=RunnerConfig(max_tool_concurrency=1),
    )
    async for ev in r_appr.run("t-sem-appr", "go"):
        if isinstance(ev, InteractionRequestedEvent):
            await asyncio.wait_for(allow_finished.wait(), timeout=1.0)
            channel.resolve(
                InteractionResponse(
                    interaction_id=ev.pending.interaction_id, decision="approve"
                )
            )


async def test_whole_turn_usage_aggregation_and_zero_call_resume() -> None:
    @tool
    def noop() -> str:
        return "ok"

    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            ScriptedTurn(
                text="turn1",
                usage=Usage(input_tokens=60, output_tokens=10, total_tokens=70),
            ),
            ScriptedTurn(
                text="Summary of turn 1.",
                usage=Usage(input_tokens=20, output_tokens=10, total_tokens=30),
            ),
            ScriptedTurn(
                text="cut",
                finish_reason="length",
                usage=Usage(input_tokens=15, output_tokens=10, total_tokens=25),
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c1", name="noop"),),
                usage=Usage(input_tokens=30, output_tokens=10, total_tokens=40),
            ),
            ScriptedTurn(
                text="final",
                usage=Usage(input_tokens=40, output_tokens=15, total_tokens=55),
            ),
        ],
        context_window=100,
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[noop],
        compactor=Compactor(threshold=0.5),
    )
    r1 = await runner.run_to_completion("t-usage", "u1")
    assert r1.usage == Usage(input_tokens=60, output_tokens=10, total_tokens=70)

    r2 = await runner.run_to_completion("t-usage", "u2")
    assert r2.usage == Usage(input_tokens=105, output_tokens=45, total_tokens=150)
    assert r2.assistant_message and r2.assistant_message.usage == Usage(
        input_tokens=40, output_tokens=15, total_tokens=55
    )
    cmp_ev = next(e for e in r2.events if isinstance(e, CompactedEvent))
    assert cmp_ev.usage == Usage(input_tokens=20, output_tokens=10, total_tokens=30)

    class _DupUsageStreamModel(BaseModelClient):
        @property
        def origin(self) -> tuple[str, ...]:
            return ("fake", "dup")

        async def stream(self, request):
            u = Usage(input_tokens=10, output_tokens=5, total_tokens=15)
            yield UsageEvent(usage=u)
            yield TextDeltaEvent(delta="hi")
            yield UsageEvent(usage=u)
            yield ModelCompletedEvent(
                message=AssistantMessage.from_content("hi", usage=u)
            )

    dup_res = await AgentRunner(model=_DupUsageStreamModel()).run_to_completion(
        "t-dup-u", "hi"
    )
    assert dup_res.usage == Usage(input_tokens=10, output_tokens=5, total_tokens=15)

    p_store = InMemorySessionStore()
    p_chan = DurableInteractionChannel(p_store)

    class _AskAll:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            return Ask(InteractionRequest(kind="tool_approval"))

    p_runner = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(ToolCall(id="c_p", name="noop"),),
                    usage=Usage(input_tokens=80, output_tokens=20, total_tokens=100),
                )
            ]
        ),
        store=p_store,
        tools=[noop],
        authorizer=_AskAll(),
        interaction=p_chan,
    )
    paused = await p_runner.run_to_completion("t-p-u", "run")
    assert paused.paused is not None
    stopped_resume = await p_runner.resume_to_completion(
        "t-p-u",
        paused.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused.paused.interaction_id,
            decision="cancel",
            stop=True,
        ),
    )
    assert stopped_resume.usage is None
