from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chrysa.compact import ThresholdCompactor
from chrysa.hooks import (
    ContextInjector,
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
from chrysa.llm import PromptTooLongError
from chrysa.observability import NullObserver
from chrysa.runner import AgentRunner, DrainToken, Inbox, RunContext, RunOptions
from chrysa.stores import InMemorySessionStore, SqliteSessionStore
from chrysa.testing import FakeModelClient, ScriptedTurn
from chrysa.tools import ToolContext, tool
from chrysa.types import (
    AssistantMessage,
    CompactedEvent,
    CompactEndEvent,
    CompactStartEvent,
    ImageBlock,
    InteractionRequestedEvent,
    RunPausedEvent,
    TextBlock,
    TextDeltaEvent,
    ToolCall,
    ToolResultMessage,
    TurnEndEvent,
    TurnRollbackEvent,
    Usage,
    UserMessage,
    text_content,
    wire_text,
)


async def test_minimal_runner_multi_turn() -> None:
    model = FakeModelClient(
        [
            ScriptedTurn(text="Hello!", chunk_size=2),
            ScriptedTurn(text="Second reply."),
        ]
    )
    runner = AgentRunner(model=model)

    r1 = await runner.run_to_completion("t1", "Hi")
    assert r1.assistant_message is not None
    assert text_content(r1.assistant_message) == "Hello!"
    assert (
        "".join(e.delta for e in r1.events if isinstance(e, TextDeltaEvent)) == "Hello!"
    )

    r2 = await runner.run_to_completion("t1", "Again")
    assert r2.assistant_message is not None
    assert text_content(r2.assistant_message) == "Second reply."
    assert len(model.requests[1].messages) == 3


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
    compactor = ThresholdCompactor(token_threshold=100_000, keep_recent=2)

    @tool
    def ping() -> str:
        return "pong"

    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="r2", usage=Usage(input_tokens=20, output_tokens=5)),
            # Turn 3 triggers PTL -> runner forces compaction -> compact call -> retried reply
            ScriptedTurn(error=PromptTooLongError("context window exceeded")),
            ScriptedTurn(text="Compacted turns 1 and 2."),
            ScriptedTurn(text="r3 after compact"),
            # Offline runner.compact() call
            ScriptedTurn(text="Offline compact summary."),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[ping],
        compactor=compactor,
        default_options=RunOptions(system_prompt="SYS-PREFIX"),
    )

    await runner.run_to_completion("t-ptl", "u1")
    await runner.run_to_completion("t-ptl", "u2")
    r3 = await runner.run_to_completion("t-ptl", "u3")

    assert r3.assistant_message is not None
    assert text_content(r3.assistant_message) == "r3 after compact"
    assert any(isinstance(e, CompactStartEvent) and e.force is True for e in r3.events)
    assert any(isinstance(e, CompactedEvent) for e in r3.events)
    assert any(isinstance(e, CompactEndEvent) and e.ok is True for e in r3.events)

    # Compaction call (index 3) strictly reused the main loop's system prompt and tools.
    compact_req = model.requests[3]
    assert compact_req.system_prompt == "SYS-PREFIX"
    assert [t.name for t in compact_req.tools] == ["ping"]

    # The retried request starts with the compact carrier and masks the usage of
    # retained pre-compaction messages, while full history keeps all 6 messages.
    retried = model.requests[4].messages
    assert text_content(retried[0]) == ""
    assert wire_text(retried[0]).startswith("<compact>")
    r2_retained = [
        m
        for m in retried
        if isinstance(m, AssistantMessage) and text_content(m) == "r2"
    ]
    assert len(r2_retained) == 1
    assert r2_retained[0].usage is None
    full_page = await store.page_history("t-ptl", limit=20)
    assert len(full_page.messages) == 6

    # Offline compaction API works outside a turn.
    offline_ev = await runner.compact("t-ptl")
    assert offline_ev is not None
    assert isinstance(offline_ev, CompactedEvent)
    active2 = await store.load_active("t-ptl")
    assert active2.compaction is not None
    assert "Offline compact summary." in wire_text(active2.compaction.message)


async def test_compaction_ptl_fallback_and_empty_rejection() -> None:
    store = InMemorySessionStore()
    compactor = ThresholdCompactor(
        token_threshold=50, keep_recent=1, ptl_retries=3, drop_ratio=0.5
    )
    model = FakeModelClient(
        [
            ScriptedTurn(text="a1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="a2", usage=Usage(input_tokens=60, output_tokens=5)),
            # Pre-turn online compact:
            # 1) original messages (with image) -> PTL
            ScriptedTurn(error=PromptTooLongError("too long with image")),
            # 2) media-stripped messages -> PTL
            ScriptedTurn(error=PromptTooLongError("still too long")),
            # 3) head round dropped -> succeeds
            ScriptedTurn(text="Trimmed compact."),
            # Main turn 3 response
            ScriptedTurn(text="a3"),
        ]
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
    # Attempt 1 kept image; attempt 2 stripped image; attempt 3 dropped head round.
    assert any(isinstance(b, ImageBlock) for b in model.requests[2].messages[0].content)
    assert not any(
        isinstance(b, ImageBlock) for b in model.requests[3].messages[0].content
    )
    assert len(model.requests[4].messages) < len(model.requests[3].messages)

    # Empty compact output fails gracefully online: emits CompactEndEvent(ok=False) and continues.
    store2 = InMemorySessionStore()
    model2 = FakeModelClient(
        [
            ScriptedTurn(text="b1", usage=Usage(input_tokens=10, output_tokens=5)),
            ScriptedTurn(text="b2", usage=Usage(input_tokens=60, output_tokens=5)),
            ScriptedTurn(text="   "),  # invalid empty compact
            ScriptedTurn(text="b3 still works"),
        ]
    )
    runner2 = AgentRunner(
        model=model2,
        store=store2,
        compactor=ThresholdCompactor(token_threshold=50, keep_recent=0),
    )
    await runner2.run_to_completion("t-empty", "u1")
    await runner2.run_to_completion("t-empty", "u2")
    r3_empty = await runner2.run_to_completion("t-empty", "u3")
    assert r3_empty.assistant_message is not None
    assert text_content(r3_empty.assistant_message) == "b3 still works"
    assert any(
        isinstance(e, CompactEndEvent) and e.ok is False for e in r3_empty.events
    )


async def test_output_truncation_auto_continue_and_exhaustion() -> None:
    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            # Truncated even when tool_calls are present
            ScriptedTurn(
                text="half...",
                tool_calls=(ToolCall(id="c_cut", name="noop"),),
                finish_reason="length",
            ),
            ScriptedTurn(text="complete answer", finish_reason="stop"),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        default_options=RunOptions(output_retries=2, retry_prompt="Be shorter."),
    )
    res = await runner.run_to_completion("t-trunc", "write essay")
    assert any(
        isinstance(e, TurnRollbackEvent) and e.reason == "output_truncated"
        for e in res.events
    )
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "complete answer"
    # Retry prompt was sent in <system-reminder> on the 2nd request, never stored in session.
    retry_req_last = wire_text(model.requests[1].messages[-1])
    assert "<system-reminder>" in retry_req_last
    assert "Be shorter." in retry_req_last
    stored_texts = [wire_text(s.message) for s in await store.get_messages("t-trunc")]
    assert not any("Be shorter." in t for t in stored_texts)

    # Exhausting retries yields rollback + TurnComplete(assistant_message=None).
    model2 = FakeModelClient(
        [
            ScriptedTurn(text="cut1", finish_reason="length"),
            ScriptedTurn(text="cut2", finish_reason="length"),
        ]
    )
    runner2 = AgentRunner(model=model2, default_options=RunOptions(output_retries=1))
    res2 = await runner2.run_to_completion("t-trunc2", "essay")
    assert res2.assistant_message is None
    assert any(
        isinstance(e, TurnRollbackEvent) and e.reason == "output_retry_exhausted"
        for e in res2.events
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
    stop_injected = wire_text(model.requests[2].messages[-1])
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
        "t-inb", "start", context=RunContext(thread_id="t-inb", inbox=inbox)
    )
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "Included X!"
    # The interjection was delivered to the second model call.
    assert any(
        text_content(m) == "Wait, also include X" for m in model.requests[1].messages
    )

    # Drain stops before next model call cleanly.
    drain.request_drain("server_restart")
    model_drain = FakeModelClient([ScriptedTurn(text="never reached")])
    runner_d = AgentRunner(model=model_drain)
    res_d = await runner_d.run_to_completion(
        "t-dr", "hi", context=RunContext(thread_id="t-dr", drain_token=drain)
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
    class _WsProvider:
        key = "env"
        tag = "env"
        every = 0

        async def provide(self, ctx: HookContext) -> str | None:
            return f"workspace: {ctx.payload.get('workspace', '')}"

    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            ScriptedTurn(text="r1", usage=Usage(input_tokens=10, output_tokens=5)),
            # Turn 2 triggers mid-loop PTL -> compacts -> rebuilds <env> with workspace
            ScriptedTurn(error=PromptTooLongError("too long")),
            ScriptedTurn(text="Compacted r1."),
            # Retried reply hits length -> output_retries=1
            ScriptedTurn(text="half", finish_reason="length"),
            # Next attempt finishes normally but has a malformed tool call (must reset output_retries!)
            ScriptedTurn(
                tool_calls=(ToolCall(id="", name="bad"),), finish_reason="tool_calls"
            ),
            ScriptedTurn(text="clean final"),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        context_injector=ContextInjector([_WsProvider()]),
        compactor=ThresholdCompactor(token_threshold=100_000, keep_recent=1),
        default_options=RunOptions(output_retries=2, retry_prompt="LIMIT_REMINDER"),
    )
    ctx = RunContext(thread_id="t-re", workspace="/repo/chrysa")
    await runner.run_to_completion("t-re", "u1", context=ctx)
    r2 = await runner.run_to_completion("t-re", "u2", context=ctx)
    assert r2.assistant_message is not None
    assert text_content(r2.assistant_message) == "clean final"

    # Rebuilt user message kept human content pure and injected workspace properly.
    rebuilt_user = model.requests[3].messages[-1]
    assert isinstance(rebuilt_user, UserMessage)
    assert text_content(rebuilt_user) == "u2"
    assert "workspace: /repo/chrysa" in wire_text(rebuilt_user)

    # Request 4 (after length) had LIMIT_REMINDER; Request 5 (after malformed call) must NOT!
    assert "LIMIT_REMINDER" in wire_text(model.requests[4].messages[-1])
    assert "LIMIT_REMINDER" not in wire_text(model.requests[5].messages[-1])


async def test_resume_notifies_observer_and_truncates_large_answer() -> None:
    ended: list[str] = []

    class _Obs(NullObserver):
        async def on_tool_end(
            self, thread_id: str, call: ToolCall, result: ToolResultMessage
        ) -> None:
            ended.append(f"{call.id}:{result.meta.get('truncated', False)}")

    store = InMemorySessionStore()
    channel = DurableInteractionChannel(store)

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
        interaction=channel,
        observer=_Obs(),
        default_options=RunOptions(tool_max_bytes=120),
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
