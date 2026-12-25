from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chrysa import (
    AgentRunner,
    Allow,
    Ask,
    AssistantMessage,
    BaseModelClient,
    CallableHook,
    CompactedEvent,
    Compactor,
    DrainToken,
    DurableInteractionChannel,
    ErrorEvent,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookRegistry,
    Inbox,
    InMemorySessionStore,
    InteractionRequest,
    InteractionResponse,
    InterjectionEvent,
    ModelCompletedEvent,
    OutputTruncatedEvent,
    RateLimitError,
    RunContext,
    RunnerConfig,
    RunPausedEvent,
    TextBlock,
    TextDeltaEvent,
    ToolCall,
    ToolContext,
    ToolOffloader,
    ToolResultMessage,
    TransientModelError,
    TurnEndEvent,
    TurnRollbackEvent,
    TurnStartEvent,
    Usage,
    UsageEvent,
    UserMessage,
    text_content,
    tool,
)
from chrysa.testing import FakeModelClient, ScriptedTurn


async def test_output_truncation_text_continuation() -> None:
    store = InMemorySessionStore()
    model = FakeModelClient(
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
    res = await AgentRunner(model=model, store=store).run_to_completion(
        "t-cont-txt", "write long report"
    )
    trunc_evs = [e for e in res.events if isinstance(e, OutputTruncatedEvent)]
    assert [text_content(e.message) for e in trunc_evs] == ["Part 1.", "Part 2."]
    assert [e.max_tokens for e in trunc_evs] == [4096, 4096]
    assert not any(isinstance(e, TurnRollbackEvent) for e in res.events)
    assert res.assistant_message and text_content(res.assistant_message) == "Part 3."

    stored_msgs = [s.message for s in await store.get_messages("t-cont-txt")]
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


async def test_output_truncation_tool_call_rollback_and_abort() -> None:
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
    res_tc = await AgentRunner(model=model_tc, store=store_tc).run_to_completion(
        "t-trunc-tc", "write big file"
    )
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
    assert any(
        text_content(m) == "Wait, also include X" for m in model.requests[1].messages
    )
    interj_events = [e for e in res.events if isinstance(e, InterjectionEvent)]
    assert len(interj_events) == 1
    assert [text_content(m) for m in interj_events[0].messages] == [
        "Wait, also include X"
    ]

    drain.request_drain("server_restart")
    model_drain = FakeModelClient([ScriptedTurn(text="never reached")])
    runner_d = AgentRunner(model=model_drain)
    res_d = await runner_d.run_to_completion(
        "t-dr", "hi", context=RunContext(drain_token=drain)
    )
    assert res_d.drained is True
    assert len(model_drain.requests) == 0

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


async def test_transient_stream_error_retries_without_duplicating_user_message() -> (
    None
):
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

    stale_store = InMemorySessionStore()
    await stale_store.append_messages(
        "t-stale-none",
        [
            UserMessage.from_content("do work"),
            AssistantMessage(
                tool_calls=(ToolCall(id="c_dangling", name="bash"),),
                finish_reason="tool_calls",
            ),
        ],
        workspace="/old",
    )
    healed = await AgentRunner(
        model=FakeModelClient([ScriptedTurn(text="healed")]), store=stale_store
    ).run_to_completion("t-stale-none", None, context=RunContext(workspace="/healed"))
    assert (
        healed.assistant_message and text_content(healed.assistant_message) == "healed"
    )
    rec = await stale_store.get_session("t-stale-none")
    assert rec is not None and rec.workspace == "/healed" and rec.message_count == 4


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


def test_inbox_queue_mutations_and_promotion() -> None:
    inbox = Inbox()
    q1 = inbox.push("first draft", mode="queue")
    q2 = inbox.push(
        UserMessage.from_content(
            "second",
            injected="<ctx>keep</ctx>",
            meta={"source": "ui", "is_interjection": True},
        ),
        mode="queue",
    )
    q3 = inbox.push("third", mode="queue")

    assert [m.id for m in inbox.queued] == [q1.id, q2.id, q3.id]
    assert q1.meta == {"is_queued": True}
    assert q2.meta == {"source": "ui", "is_queued": True}

    updated_q1 = inbox.update(q1.id, "first edited")
    assert updated_q1 is not None
    assert updated_q1.id == q1.id
    assert text_content(updated_q1) == "first edited"
    assert updated_q1.meta == {"is_queued": True}

    updated_q2_text = inbox.update(q2.id, "second text only")
    assert updated_q2_text is not None and updated_q2_text.injected == q2.injected

    updated_q2 = inbox.update(
        q2.id,
        UserMessage.from_content(
            [TextBlock("second replaced")],
            id="ignored-id",
            meta={"custom": 1, "is_interjection": True},
        ),
    )
    assert updated_q2 is not None
    assert updated_q2.id == q2.id
    assert updated_q2.meta == {"custom": 1, "is_queued": True}
    assert [m.id for m in inbox.queued] == [q1.id, q2.id, q3.id]

    removed = inbox.remove(q2.id)
    assert removed == updated_q2
    assert inbox.remove(q2.id) is None
    assert inbox.update(q2.id, "gone") is None
    assert [m.id for m in inbox.queued] == [q1.id, q3.id]

    promoted = inbox.promote(q3.id)
    assert promoted is not None
    assert promoted.id == q3.id
    assert promoted.meta == {"is_interjection": True}
    assert inbox.promote(q3.id) is None
    assert [m.id for m in inbox.queued] == [q1.id]

    assert inbox.drain_interjections() == [promoted]
    assert inbox.drain_queued() == [updated_q1]
    assert inbox.queued == ()
    assert inbox.update(q1.id, "too late") is None


async def test_inbox_queued_batch_chaining_hooks_and_usage() -> None:
    inbox = Inbox()
    q_ids: dict[str, str] = {}
    stop_calls = 0

    @tool
    def work_tool() -> str:
        q1 = inbox.push("Q1 raw", mode="queue")
        q2 = inbox.push("Q2 deleted", mode="queue")
        q3 = inbox.push("Q3 keep", mode="queue")
        q4 = inbox.push("Q4 promote in stop", mode="queue")
        inbox.push("I1 steer now", mode="interject")
        inbox.update(q1.id, "Q1 refined")
        inbox.remove(q2.id)
        q_ids.update(q1=q1.id, q3=q3.id, q4=q4.id)
        return "tool-ok"

    @tool
    def followup_tool() -> str:
        assert inbox.update(q_ids["q1"], "already dequeued") is None
        inbox.push("Q5 wave two", mode="queue")
        return "followup-ok"

    hooks = HookRegistry()

    @hooks.on("UserPromptSubmit")
    def on_submit(ctx: HookContext):
        return HookAdditionalContext(text=f"turn-msgs={len(ctx.messages)}")

    @hooks.on("Stop")
    async def on_stop(ctx: HookContext):
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            return HookBlock(reason="Verify before finishing turn 1.")
        if stop_calls == 2:
            inbox.promote(q_ids["q4"])
        return None

    model = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="c1", name="work_tool"),),
                usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
            ),
            ScriptedTurn(
                text="After interjection, ready to stop.",
                usage=Usage(input_tokens=20, output_tokens=5, total_tokens=25),
            ),
            ScriptedTurn(
                text="Verified turn 1.",
                usage=Usage(input_tokens=25, output_tokens=5, total_tokens=30),
            ),
            ScriptedTurn(
                text="Handled promoted Q4, turn 1 done.",
                usage=Usage(input_tokens=30, output_tokens=10, total_tokens=40),
            ),
            ScriptedTurn(
                tool_calls=(ToolCall(id="c2", name="followup_tool"),),
                usage=Usage(input_tokens=40, output_tokens=10, total_tokens=50),
            ),
            ScriptedTurn(
                text="Turn 2 complete.",
                usage=Usage(input_tokens=50, output_tokens=10, total_tokens=60),
            ),
            ScriptedTurn(
                text="Turn 3 wave two complete.",
                usage=Usage(input_tokens=60, output_tokens=15, total_tokens=75),
            ),
        ]
    )
    store = InMemorySessionStore()
    runner = AgentRunner(
        model=model, store=store, tools=[work_tool, followup_tool], hooks=hooks
    )
    res = await runner.run_to_completion(
        "t-queue-chain", "Task 1", context=RunContext(inbox=inbox)
    )

    assert inbox.queued == ()
    assert (
        res.assistant_message
        and text_content(res.assistant_message) == "Turn 3 wave two complete."
    )
    assert res.usage == Usage(input_tokens=235, output_tokens=60, total_tokens=295)

    interjections = [e for e in res.events if isinstance(e, InterjectionEvent)]
    assert [[text_content(m) for m in ev.messages] for ev in interjections] == [
        ["I1 steer now"],
        ["Q4 promote in stop"],
    ]
    assert interjections[1].messages[0].id == q_ids["q4"]

    turn_starts = [e for e in res.events if isinstance(e, TurnStartEvent)]
    assert len(turn_starts) == 3
    assert [text_content(m) for m in turn_starts[0].messages] == ["Task 1"]
    assert [m.id for m in turn_starts[1].messages] == [q_ids["q1"], q_ids["q3"]]
    assert [text_content(m) for m in turn_starts[1].messages] == [
        "Q1 refined",
        "Q3 keep",
    ]
    assert turn_starts[1].user_message_id == q_ids["q3"]
    assert "<system-reminder>" in text_content(
        turn_starts[1].messages[-1], include_injected=True
    )
    assert [text_content(m) for m in turn_starts[2].messages] == ["Q5 wave two"]

    turn_ends = [e for e in res.events if isinstance(e, TurnEndEvent)]
    assert [e.usage for e in turn_ends] == [
        Usage(input_tokens=85, output_tokens=25, total_tokens=110),
        Usage(input_tokens=90, output_tokens=20, total_tokens=110),
        Usage(input_tokens=60, output_tokens=15, total_tokens=75),
    ]


async def test_inbox_queue_preserved_on_pause_stop_drain_and_error() -> None:
    @tool
    def gated() -> str:
        return "gated-ok"

    class _AskGated:
        async def authorize(self, call: ToolCall, ctx: ToolContext):
            if call.name == "gated":
                return Ask(InteractionRequest(kind="tool_approval"))
            return Allow()

    store = InMemorySessionStore()
    inbox = Inbox()
    q_resume = inbox.push("Run after resume", mode="queue")
    runner = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(ToolCall(id="cg1", name="gated"),),
                    usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
                ),
                ScriptedTurn(
                    text="Turn 1 resumed done.",
                    usage=Usage(input_tokens=15, output_tokens=5, total_tokens=20),
                ),
                ScriptedTurn(
                    tool_calls=(ToolCall(id="cg2", name="gated"),),
                    usage=Usage(input_tokens=20, output_tokens=5, total_tokens=25),
                ),
            ]
        ),
        store=store,
        tools=[gated],
        authorizer=_AskGated(),
        interaction="durable",
    )
    ctx = RunContext(inbox=inbox)
    paused1 = await runner.run_to_completion("t-q-pause", "Start", context=ctx)
    assert paused1.paused is not None
    assert [m.id for m in inbox.queued] == [q_resume.id]

    resumed = await runner.resume_to_completion(
        "t-q-pause",
        paused1.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused1.paused.interaction_id, decision="approve"
        ),
        context=ctx,
    )
    assert inbox.queued == ()
    assert resumed.paused is not None
    assert resumed.paused.tool_call_id == "cg2"
    assert resumed.assistant_message is None
    assert resumed.usage == Usage(input_tokens=15, output_tokens=5, total_tokens=20)
    assert any(
        isinstance(e, RunPausedEvent) and e.pending.tool_call_id == "cg2"
        for e in resumed.events
    )

    q_after_stop = inbox.push("Should stay queued on stop=True", mode="queue")
    stopped = await runner.resume_to_completion(
        "t-q-pause",
        resumed.paused.interaction_id,
        InteractionResponse(
            interaction_id=resumed.paused.interaction_id,
            decision="cancel",
            stop=True,
        ),
        context=ctx,
    )
    assert (
        stopped.assistant_message is not None
        and stopped.assistant_message.tool_calls[0].id == "cg2"
    )
    assert [m.id for m in inbox.queued] == [q_after_stop.id]

    @tool
    def plain_tool() -> str:
        return "ok"

    inbox_err = Inbox()
    q_err = inbox_err.push("Do not run after max_iterations", mode="queue")
    err_runner = AgentRunner(
        model=FakeModelClient(
            [ScriptedTurn(tool_calls=(ToolCall(id="c_loop", name="plain_tool"),))]
        ),
        tools=[plain_tool],
        config=RunnerConfig(max_iterations=1),
    )
    err_res = await err_runner.run_to_completion(
        "t-q-err",
        "loop",
        context=RunContext(inbox=inbox_err),
    )
    assert any(
        isinstance(e, ErrorEvent) and e.code == "max_iterations" for e in err_res.events
    )
    assert [m.id for m in inbox_err.queued] == [q_err.id]

    inbox_drain = Inbox()
    drain_tok = DrainToken()
    q_drain = inbox_drain.push("Do not run when draining", mode="queue")
    drain_hooks = HookRegistry()

    @drain_hooks.on("Stop")
    def stop_and_drain(ctx: HookContext):
        drain_tok.request_drain("shutdown")
        return None

    drain_runner = AgentRunner(
        model=FakeModelClient([ScriptedTurn(text="Turn 1 done right before drain")]),
        hooks=drain_hooks,
    )
    drain_res = await drain_runner.run_to_completion(
        "t-q-drain",
        "go",
        context=RunContext(inbox=inbox_drain, drain_token=drain_tok),
    )
    assert drain_res.drained is True
    assert (
        drain_res.assistant_message
        and text_content(drain_res.assistant_message)
        == "Turn 1 done right before drain"
    )
    assert [m.id for m in inbox_drain.queued] == [q_drain.id]


async def test_output_truncation_max_continuations_cap() -> None:
    with pytest.raises(ValueError, match="max_continuations"):
        RunnerConfig(max_continuations=-1)

    store = InMemorySessionStore()
    model = FakeModelClient(
        [
            ScriptedTurn(text="seg-1", finish_reason="length"),
            ScriptedTurn(text="seg-2", finish_reason="length"),
            ScriptedTurn(text="seg-3", finish_reason="length"),
            ScriptedTurn(text="seg-4-never-called", finish_reason="stop"),
        ]
    )
    runner = AgentRunner(
        model=model,
        store=store,
        config=RunnerConfig(max_continuations=2),
    )
    res = await runner.run_to_completion("t-cap", "long essay")
    trunc_events = [e for e in res.events if isinstance(e, OutputTruncatedEvent)]
    assert [text_content(e.message) for e in trunc_events] == [
        "seg-1",
        "seg-2",
        "seg-3",
    ]
    assert res.assistant_message and text_content(res.assistant_message) == "seg-3"
    assert len(model.requests) == 3

    stored = [s.message for s in await store.get_messages("t-cap")]
    assert isinstance(stored[-1], AssistantMessage)
    assert text_content(stored[-1]) == "seg-3"

    zero_store = InMemorySessionStore()
    zero_model = FakeModelClient(
        [
            ScriptedTurn(text="single-cut", finish_reason="length"),
            ScriptedTurn(text="unreachable", finish_reason="stop"),
        ]
    )
    zero_res = await AgentRunner(
        model=zero_model,
        store=zero_store,
        config=RunnerConfig(max_continuations=0),
    ).run_to_completion("t-zero-cont", "short")
    assert (
        zero_res.assistant_message
        and text_content(zero_res.assistant_message) == "single-cut"
    )
    assert len(zero_model.requests) == 1


async def test_runner_workspace_precedence_and_offloader_override(
    tmp_path: Path,
) -> None:
    seen_ws: list[str] = []
    seen_hook_tmp: list[str] = []
    store = InMemorySessionStore()
    hooks = HookRegistry()
    hooks.register(
        "UserPromptSubmit",
        lambda ctx: seen_hook_tmp.append(ctx.temp_dir("hooks").parent.name) or None,
    )

    @tool
    async def dump_ws(ctx: ToolContext) -> str:
        seen_ws.append(ctx.workspace)
        return "B" * 300

    base = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(tool_calls=(ToolCall(id="c1", name="dump_ws"),)),
                ScriptedTurn(text="t1"),
                ScriptedTurn(tool_calls=(ToolCall(id="c2", name="dump_ws"),)),
                ScriptedTurn(text="t2"),
                ScriptedTurn(tool_calls=(ToolCall(id="c3", name="dump_ws"),)),
                ScriptedTurn(text="t3"),
                ScriptedTurn(tool_calls=(ToolCall(id="c4", name="dump_ws"),)),
                ScriptedTurn(text="t4"),
            ]
        ),
        workspace=Path("/repos/default"),
        store=store,
        hooks=hooks,
        tools=[dump_ws],
        offloader=ToolOffloader(max_bytes=120, preview_bytes=40, writer=tmp_path),
    )

    await base.run_to_completion("s-default", "go")
    rec_default = await store.get_session("s-default")
    assert rec_default is not None and rec_default.workspace == "/repos/default"

    await base.run_to_completion(
        "s-custom", "go", context=RunContext(workspace="/repos/custom")
    )
    await base.run_to_completion("s-custom", "follow-up")
    rec_custom = await store.get_session("s-custom")
    assert rec_custom is not None and rec_custom.workspace == "/repos/custom"

    raw_view = base.override(workspace="/repos/worktree", offloader=None)
    await raw_view.run_to_completion("s-wt", "raw")
    wt_msgs = [s.message for s in await store.get_messages("s-wt")]
    tool_msgs = [m for m in wt_msgs if isinstance(m, ToolResultMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].meta.get("offloaded") is None
    assert text_content(tool_msgs[0]) == "B" * 300

    cleared = base.override(workspace=None)
    assert cleared.workspace == ""

    assert seen_ws == [
        "/repos/default",
        "/repos/custom",
        "/repos/custom",
        "/repos/worktree",
    ]
    assert seen_hook_tmp == [
        "-repos-default",
        "-repos-custom",
        "-repos-custom",
        "-repos-worktree",
    ]

    block_hooks = HookRegistry()
    block_hooks.register("UserPromptSubmit", lambda ctx: HookBlock("blocked"))
    await base.override(hooks=block_hooks).run_to_completion("s-never", "blocked")
    assert await store.get_session("s-never") is None
