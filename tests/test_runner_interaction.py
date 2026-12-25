from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chrysa import (
    DEFAULT_TOOL_POLICY,
    AgentRunner,
    Allow,
    AllowAllPolicy,
    Ask,
    BaseToolPolicy,
    Deny,
    DurableInteractionChannel,
    HookAddition,
    HookContext,
    HookDeny,
    HookRegistry,
    InteractionRequest,
    InteractionRequestedEvent,
    InteractionResponse,
    LocalInteractionChannel,
    MemorySessionStore,
    NullObserver,
    PauseSignal,
    PendingInteraction,
    PolicyDecision,
    RulePolicy,
    RunContext,
    RunnerConfig,
    RunPausedEvent,
    SqliteSessionStore,
    ToolCall,
    ToolCallStartEvent,
    ToolContext,
    ToolOffloader,
    ToolResultMessage,
    TurnEndEvent,
    text_content,
    tool,
)
from chrysa.testing import FakeModelClient, ScriptedTurn


async def test_parallel_tools_allowed_does_not_wait_for_ask_and_preserves_order() -> (
    None
):
    allowed_ran = asyncio.Event()
    channel = LocalInteractionChannel()

    @tool
    async def fast_read(path: str) -> str:
        allowed_ran.set()
        return f"read:{path}"

    @tool
    async def risky_run(cmd: str) -> str:
        return f"ran:{cmd}"

    class _Policy:
        async def check(self, call: ToolCall, ctx: ToolContext):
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
    store = MemorySessionStore()
    runner = AgentRunner(
        model=model,
        store=store,
        tools=[fast_read, risky_run],
        tool_policy=_Policy(),
        interaction=channel,
    )

    async for ev in runner.run("t-par", "do both"):
        if isinstance(ev, InteractionRequestedEvent):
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

        class _Policy:
            async def check(self, call: ToolCall, ctx: ToolContext):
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
            tool_policy=_Policy(),
            interaction=channel,
        )

        r1 = await runner.run_to_completion("t-dur", "deploy prod")
        assert r1.paused is not None
        assert r1.paused.stage == "approval"
        assert r1.paused.request.kind == "deploy_approval"
        assert len(await store.list_pending("t-dur")) == 1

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


async def test_durable_multi_pending_batch_resume(tmp_path: Path) -> None:
    async with SqliteSessionStore(tmp_path / "multi.db") as store:
        channel = DurableInteractionChannel(store)

        @tool
        async def act(tag: str) -> str:
            return f"acted:{tag}"

        class _AskAll:
            async def check(self, call: ToolCall, ctx: ToolContext):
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
            tool_policy=_AskAll(),
            interaction=channel,
        )

        r1 = await runner.run_to_completion("t-mp", "run both")
        assert r1.paused is not None
        pendings = await store.list_pending("t-mp")
        assert len(pendings) == 2
        p1, p2 = pendings[0], pendings[1]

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
            return HookAddition(text="Please double check your answer.")
        return None

    hooks.register("Stop", stop_hook)
    hooks.register(
        "PreToolUse", lambda ctx: HookDeny(reason="forbidden"), matcher="secret_tool"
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
    stop_injected = text_content(model.requests[2].messages[-1], include_injected=True)
    assert stop_injected.startswith("<system-reminder>")
    assert "Please double check your answer." in stop_injected

    block_hooks = HookRegistry()
    block_hooks.register("UserPromptSubmit", lambda ctx: HookDeny(reason="blocked"))
    model_unused = FakeModelClient([])
    runner_b = AgentRunner(model=model_unused, hooks=block_hooks)
    res_b = await runner_b.run_to_completion("t-blk", "nope")
    assert res_b.assistant_message is None
    assert len(model_unused.requests) == 0


async def test_deny_policy_skips_execution() -> None:
    called = False

    @tool
    def danger() -> str:
        nonlocal called
        called = True
        return "boom"

    class _DenyAll:
        async def check(self, call: ToolCall, ctx: ToolContext):
            return Deny("policy rejected")

    model = FakeModelClient(
        [
            ScriptedTurn(tool_calls=(ToolCall(id="c1", name="danger"),)),
            ScriptedTurn(text="understood"),
        ]
    )
    runner = AgentRunner(model=model, tools=[danger], tool_policy=_DenyAll())
    res = await runner.run_to_completion("t-deny", "do it")
    assert called is False
    assert res.assistant_message is not None
    assert text_content(res.assistant_message) == "understood"


async def test_resume_notifies_observer_and_offloads_large_answer(
    tmp_path: Path,
) -> None:
    ended: list[str] = []

    class _Obs(NullObserver):
        async def on_tool_end(
            self, session_id: str, call: ToolCall, result: ToolResultMessage
        ) -> None:
            ended.append(f"{call.id}:{result.meta.get('offloaded', False)}")

    store = MemorySessionStore()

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
        offloader=ToolOffloader(max_bytes=120, preview_bytes=40, writer=tmp_path),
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
    saved = tmp_path / "t-res-obs" / "ask_user_c_ask.txt"
    assert saved.read_text(encoding="utf-8") == "A" * 500


async def test_inprocess_rejection_single_stops_and_mixed_continues() -> None:
    executed: list[str] = []

    @tool
    async def safe_tool() -> str:
        executed.append("safe")
        return "safe-ok"

    @tool
    async def guarded_tool() -> str:
        executed.append("guarded")
        return "guarded-ok"

    class _Policy:
        async def check(self, call: ToolCall, ctx: ToolContext):
            if call.name == "guarded_tool":
                return Ask(InteractionRequest(kind="tool_approval"))
            return Allow()

    ch1 = LocalInteractionChannel()
    m1 = FakeModelClient(
        [
            ScriptedTurn(
                tool_calls=(ToolCall(id="g1", name="guarded_tool", arguments={}),)
            ),
            ScriptedTurn(text="should not run"),
        ]
    )
    r1 = AgentRunner(m1, tools=[guarded_tool], tool_policy=_Policy(), interaction=ch1)
    evs1: list[object] = []
    async for ev in r1.run("t-rej-only", "run guarded"):
        evs1.append(ev)
        if isinstance(ev, InteractionRequestedEvent):
            ch1.resolve(
                InteractionResponse(
                    interaction_id=ev.pending.interaction_id, decision="reject"
                )
            )

    assert len(m1.requests) == 1
    assert any(isinstance(e, TurnEndEvent) for e in evs1)
    assert executed == []

    ch2 = LocalInteractionChannel()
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
        m2, tools=[guarded_tool, safe_tool], tool_policy=_Policy(), interaction=ch2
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


async def test_inprocess_cancel_all_stops_mixed_and_tool_stage() -> None:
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

    class _Policy3:
        async def check(self, call: ToolCall, ctx: ToolContext):
            if call.name == "guarded_tool":
                return Ask(InteractionRequest(kind="tool_approval"))
            return Allow()

    ch3 = LocalInteractionChannel()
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
        m3, tools=[guarded_tool, safe_tool], tool_policy=_Policy3(), interaction=ch3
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

    ch4 = LocalInteractionChannel()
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
    store = MemorySessionStore()
    channel = DurableInteractionChannel(store)

    @tool
    def op(x: int) -> str:
        return str(x)

    class _AskAll:
        async def check(self, call: ToolCall, ctx: ToolContext):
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
        tool_policy=_AskAll(),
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

    policy = RulePolicy(allow="safe_read", default="ask")
    channel = LocalInteractionChannel()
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
        tool_policy=policy,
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


async def test_durable_batch_tool_approvals_resume_partial_and_all_rejected(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool
    def run_cmd(cmd: str) -> str:
        executed.append(cmd)
        return f"ran:{cmd}"

    @tool
    def safe_read(path: str) -> str:
        executed.append(f"read:{path}")
        return f"content:{path}"

    class _PolicyDur:
        async def check(self, call: ToolCall, ctx: ToolContext):
            if call.name == "safe_read":
                return Allow()
            return Ask(InteractionRequest(kind="tool_approval"))

    async with SqliteSessionStore(tmp_path / "batch_dur.db") as store:
        m_partial = FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(id="c1", name="run_cmd", arguments={"cmd": "a"}),
                        ToolCall(id="c2", name="safe_read", arguments={"path": "x"}),
                        ToolCall(id="c3", name="run_cmd", arguments={"cmd": "b"}),
                    )
                ),
                ScriptedTurn(text="resumed after partial batch"),
            ]
        )
        runner = AgentRunner(
            model=m_partial,
            store=store,
            tools=[run_cmd, safe_read],
            tool_policy=_PolicyDur(),
            interaction="durable",
            config=RunnerConfig(batch_tool_approvals=True),
        )
        paused = await runner.run_to_completion("t-dur-batch-1", "go")
        assert paused.paused is not None
        assert paused.paused.tool_call_ids == ("c1", "c3")
        assert len(await store.list_pending("t-dur-batch-1")) == 1
        assert executed == ["read:x"]

        resumed = await runner.resume_to_completion(
            "t-dur-batch-1",
            paused.paused.interaction_id,
            InteractionResponse(
                interaction_id=paused.paused.interaction_id,
                decision="approve",
                data={
                    "decisions": {"c1": "approve", "c3": "reject"},
                    "reason": "skip b",
                },
            ),
        )
        assert resumed.paused is None
        assert (
            resumed.assistant_message
            and text_content(resumed.assistant_message) == "resumed after partial batch"
        )
        assert executed == ["read:x", "a"]
        by_id = {
            s.message.tool_call_id: s.message
            for s in await store.get_messages("t-dur-batch-1")
            if isinstance(s.message, ToolResultMessage)
        }
        assert set(by_id) == {"c1", "c2", "c3"}
        assert not by_id["c1"].is_error and text_content(by_id["c1"]) == "ran:a"
        assert not by_id["c2"].is_error and text_content(by_id["c2"]) == "content:x"
        assert by_id["c3"].is_error and "skip b" in text_content(by_id["c3"])

        executed.clear()
        m_all_rej = FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(id="r1", name="run_cmd", arguments={"cmd": "rm1"}),
                        ToolCall(id="r2", name="run_cmd", arguments={"cmd": "rm2"}),
                    )
                ),
                ScriptedTurn(text="must not run"),
            ]
        )
        r_rej = runner.override(model=m_all_rej)
        p_rej = await r_rej.run_to_completion("t-dur-batch-2", "rm")
        assert p_rej.paused is not None
        assert p_rej.paused.tool_call_ids == ("r1", "r2")

        done_rej = await r_rej.resume_to_completion(
            "t-dur-batch-2",
            p_rej.paused.interaction_id,
            InteractionResponse(
                interaction_id=p_rej.paused.interaction_id,
                decision="reject",
                data={"reason": "denied all"},
            ),
        )
        assert executed == []
        assert len(m_all_rej.requests) == 1
        assert any(isinstance(e, TurnEndEvent) for e in done_rej.events)
        rej_msgs = [
            s.message
            for s in await store.get_messages("t-dur-batch-2")
            if isinstance(s.message, ToolResultMessage)
        ]
        assert [m.tool_call_id for m in rej_msgs] == ["r1", "r2"]
        assert all(m.is_error and "denied all" in text_content(m) for m in rej_msgs)


async def test_max_tool_concurrency_excludes_approval_and_orders_start_events() -> None:
    active = 0
    peak = 0
    started_order: list[str] = []
    allow_finished = asyncio.Event()
    channel = LocalInteractionChannel()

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
        async def check(self, call: ToolCall, ctx: ToolContext):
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
        tool_policy=_AskFirst(),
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


async def test_resume_restores_persisted_workspace_into_tool_context() -> None:
    seen: list[tuple[str, str, str]] = []
    store = MemorySessionStore()

    class _PolicyWs:
        async def check(self, call: ToolCall, ctx: ToolContext):
            seen.append(("policy", ctx.workspace, ctx.temp_dir("tasks").name))
            return Ask(InteractionRequest(kind="tool_approval"))

    @tool
    async def bash(cmd: str, ctx: ToolContext) -> str:
        seen.append(("tool", ctx.workspace, ctx.temp_dir("tasks").parent.name))
        return f"{ctx.workspace}:{cmd}"

    runner = AgentRunner(
        model=FakeModelClient(
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCall(id="c1", name="bash", arguments={"cmd": "pytest"}),
                    )
                ),
                ScriptedTurn(text="done"),
            ]
        ),
        store=store,
        tools=[bash],
        tool_policy=_PolicyWs(),
        interaction="durable",
    )
    paused = await runner.run_to_completion(
        "s-ws-res", "run tests", context=RunContext(workspace=Path("/repos/demo"))
    )
    assert paused.paused is not None

    resumed = await runner.resume_to_completion(
        "s-ws-res",
        paused.paused.interaction_id,
        InteractionResponse(
            interaction_id=paused.paused.interaction_id, decision="approve"
        ),
    )
    assert (
        resumed.assistant_message and text_content(resumed.assistant_message) == "done"
    )
    assert seen == [
        ("policy", "/repos/demo", "tasks"),
        ("tool", "/repos/demo", "-repos-demo"),
    ]


async def test_rule_policy_precedence_glob_subclass_and_override_reset() -> None:
    with pytest.raises(ValueError):
        RulePolicy(default="invalid")  # type: ignore[arg-type]

    class _SafeShellPolicy(RulePolicy):
        def deny_reason(self, call: ToolCall, context: ToolContext) -> str:
            return f"Blocked by rule: {call.name}"

        async def check(self, call: ToolCall, context: ToolContext) -> PolicyDecision:
            if call.name == "bash" and "rm -rf" in str(call.arguments.get("cmd", "")):
                return Deny("Dangerous rm -rf blocked")
            return await super().check(call, context)

    policy = _SafeShellPolicy(
        allow=("read_*", "grep"),
        ask=("read_env*",),
        deny=("read_env_secret", "drop_*"),
        default="ask",
    )
    ctx = ToolContext(session_id="s1", workspace="/app")
    assert await policy.check(ToolCall(id="1", name="read_file"), ctx) == Allow()
    ask_env = await policy.check(ToolCall(id="2", name="read_env_local"), ctx)
    assert isinstance(ask_env, Ask) and ask_env.request.kind == "tool_approval"
    assert await policy.check(ToolCall(id="3", name="read_env_secret"), ctx) == Deny(
        "Blocked by rule: read_env_secret"
    )
    assert await policy.check(
        ToolCall(id="4", name="bash", arguments={"cmd": "rm -rf /"}), ctx
    ) == Deny("Dangerous rm -rf blocked")
    ask_bash = await policy.check(
        ToolCall(id="5", name="bash", arguments={"cmd": "ls"}), ctx
    )
    assert isinstance(ask_bash, Ask)
    assert ask_bash.request.payload == {
        "tool_calls": [{"id": "5", "name": "bash", "arguments": {"cmd": "ls"}}]
    }
    with pytest.raises(AttributeError):
        policy.default = "allow"  # type: ignore[misc]

    class _CustomBasePolicy(BaseToolPolicy):
        async def check(self, call: ToolCall, context: ToolContext) -> PolicyDecision:
            return Deny(self.deny_reason(call, context))

    @tool
    def ping() -> str:
        return "pong"

    strict_runner = AgentRunner(
        model=FakeModelClient([ScriptedTurn(text="ok")]),
        tools=[ping],
        tool_policy=_CustomBasePolicy(),
    )
    reset_runner = strict_runner.override(
        model=FakeModelClient(
            [
                ScriptedTurn(tool_calls=(ToolCall(id="p1", name="ping"),)),
                ScriptedTurn(text="allowed after reset"),
            ]
        ),
        tool_policy=None,
    )
    assert reset_runner.tool_policy is DEFAULT_TOOL_POLICY
    assert isinstance(reset_runner.tool_policy, AllowAllPolicy)
    res = await reset_runner.run_to_completion("s-pol-reset", "ping")
    assert res.assistant_message and text_content(res.assistant_message) == (
        "allowed after reset"
    )
