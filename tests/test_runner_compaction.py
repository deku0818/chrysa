from __future__ import annotations

import asyncio

import pytest

from chrysa import (
    AgentRunner,
    Ask,
    AssistantMessage,
    BaseModelClient,
    CompactedEvent,
    CompactEndEvent,
    Compactor,
    CompactStartEvent,
    DurableInteractionChannel,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookRegistry,
    ImageBlock,
    InMemorySessionStore,
    InProcessSessionLock,
    InteractionRequest,
    InteractionResponse,
    ModelCompletedEvent,
    NullObserver,
    PromptTooLongError,
    RunContext,
    RunnerConfig,
    SessionBusyError,
    TextBlock,
    ToolCall,
    ToolContext,
    TransientModelError,
    Usage,
    UserMessage,
    text_content,
    tool,
)
from chrysa.testing import FakeModelClient, ScriptedTurn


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
    full_page = await store.get_history("t-ptl", limit=20)
    assert len(full_page.messages) == 6

    offline_ev = await runner.compact("t-ptl")
    assert offline_ev is not None
    assert isinstance(offline_ev, CompactedEvent)
    active2 = await store.get_model_context("t-ptl")
    assert active2.compaction is not None
    assert active2.tail == ()
    assert "Offline compact summary." in text_content(
        active2.compaction.message, include_injected=True
    )


async def test_compaction_overflow_fallback_and_empty_rejection() -> None:
    store = InMemorySessionStore()
    compactor = Compactor(threshold=0.5, overflow_retries=3, drop_ratio=0.5)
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

    active = await store.get_model_context("t-pending-size")
    assert active.compaction is not None
    assert active.compaction.up_to_seq == 2
    assert [s.seq for s in active.tail] == [3, 4]
    assert text_content(active.tail[0].message) == "u2"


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
