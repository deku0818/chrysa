from __future__ import annotations

import asyncio
import sys

from chrysa.hooks import (
    CTX_DIGEST_KEY,
    ContextInjector,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookRegistry,
    ShellHook,
    parse_wire_output,
)
from chrysa.interaction import (
    DurableInteractionChannel,
    InProcessInteractionChannel,
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)
from chrysa.observability import CompositeObserver, NullObserver
from chrysa.stores import InMemorySessionStore
from chrysa.types import TextBlock, TurnStartEvent, UserMessage


async def test_hook_registry_matcher_and_shell_hook() -> None:
    reg = HookRegistry()
    reg.register(
        "PreToolUse",
        lambda ctx: HookBlock(reason=f"blocked {ctx.payload['tool_name']}"),
        matcher=r"^bash$",
    )

    hit = await reg.dispatch_first(
        HookContext(event="PreToolUse", thread_id="t1", payload={"tool_name": "bash"})
    )
    assert hit == HookBlock(reason="blocked bash")

    miss = await reg.dispatch_first(
        HookContext(event="PreToolUse", thread_id="t1", payload={"tool_name": "read"})
    )
    assert miss is None

    shell = ShellHook(
        [
            sys.executable,
            "-c",
            (
                "import json, sys; data = json.load(sys.stdin); "
                'print(json.dumps({"decision": "allow", "additionalContext": "from-shell:" + data["event"]}))'
            ),
        ]
    )
    res = await shell.execute(HookContext(event="UserPromptSubmit", thread_id="t1"))
    assert res == HookAdditionalContext(text="from-shell:UserPromptSubmit")

    assert parse_wire_output({"decision": "block", "stopReason": "nope"}) == HookBlock(
        reason="nope"
    )

    bad_json_shell = ShellHook([sys.executable, "-c", 'print("not valid json")'])
    assert (
        await bad_json_shell.execute(
            HookContext(event="UserPromptSubmit", thread_id="t1")
        )
        is None
    )


async def test_context_injector_xml_nudge_and_transient_none() -> None:
    current: dict[str, str | None] = {"env": "workspace: /a"}

    class _EnvProvider:
        key = "env"
        tag = "env"
        every = 0

        async def provide(self, ctx: HookContext) -> str | None:
            return current["env"]

    class _LangNudge:
        key = "lang"
        tag = "system-reminder"
        every = 2

        async def provide(self, ctx: HookContext) -> str | None:
            return "reply in Chinese"

    injector = ContextInjector([_EnvProvider(), _LangNudge()])
    ctx = HookContext(event="UserPromptSubmit", thread_id="t1")

    # Turn 1: both state (<env>) and nudge (<system-reminder>) go into injected,
    # keeping user content untouched.
    m1 = await injector.inject(UserMessage.from_content("first"), [], ctx)
    assert m1.content == (TextBlock("first"),)
    assert m1.injected == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<system-reminder>\nreply in Chinese\n</system-reminder>"),
    )
    assert m1.wire_content == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<system-reminder>\nreply in Chinese\n</system-reminder>"),
        TextBlock("first"),
    )
    assert "env" in m1.meta[CTX_DIGEST_KEY]
    assert "lang" not in m1.meta[CTX_DIGEST_KEY]

    # Turn 2: unchanged state & off-cycle nudge -> injected empty, marker carried forward.
    m2 = await injector.inject(UserMessage.from_content("second"), [m1], ctx)
    assert m2.content == (TextBlock("second"),)
    assert m2.injected == ()
    assert m2.meta[CTX_DIGEST_KEY] == m1.meta[CTX_DIGEST_KEY]

    # Turn 3: transient None or whitespace-only preserves previous digest; nudge fires on turn 3.
    current["env"] = "   "
    m3 = await injector.inject(UserMessage.from_content("third"), [m1, m2], ctx)
    assert m3.content == (TextBlock("third"),)
    assert m3.injected == (
        TextBlock("<system-reminder>\nreply in Chinese\n</system-reminder>"),
    )
    assert m3.meta[CTX_DIGEST_KEY] == m1.meta[CTX_DIGEST_KEY]

    # Turn 4: env recovers with same value -> NOT re-injected!
    current["env"] = "workspace: /a"
    m4 = await injector.inject(UserMessage.from_content("fourth"), [m1, m2, m3], ctx)
    assert m4.content == (TextBlock("fourth"),)
    assert m4.injected == ()

    # Empty history (post-compaction): re-injects state block cleanly.
    m5 = await injector.inject(UserMessage.from_content("fifth"), [], ctx)
    assert m5.content == (TextBlock("fifth"),)
    assert m5.injected[0] == TextBlock("<env>\nworkspace: /a\n</env>")


async def test_inprocess_and_durable_interaction_channels() -> None:
    seen: list[str] = []

    async def on_req(tid: str, pending: PendingInteraction) -> None:
        seen.append(f"{tid}:{pending.interaction_id}")

    inproc = InProcessInteractionChannel(on_request=on_req)
    req = PendingInteraction(
        request=InteractionRequest(kind="tool_approval", payload={"tool": "bash"}),
        tool_call_id="tc_0",
        stage="authorize",
    )

    task = asyncio.create_task(inproc.request("t1", req))
    await asyncio.sleep(0)
    assert inproc.pending_ids == (req.interaction_id,)
    assert inproc.resolve(
        InteractionResponse(interaction_id=req.interaction_id, decision="approve")
    )
    resp = await task
    assert isinstance(resp, InteractionResponse)
    assert resp.decision == "approve"
    assert seen == [f"t1:{req.interaction_id}"]

    store = InMemorySessionStore()
    durable = DurableInteractionChannel(store)
    req2 = PendingInteraction(
        request=InteractionRequest(kind="ask", payload={"question": "Continue?"}),
        tool_call_id="tc_1",
        stage="tool",
    )
    sig = await durable.request("t2", req2)
    assert sig == PauseSignal(req2)
    assert await store.get_pending("t2", req2.interaction_id) == req2


async def test_composite_observer_isolates_failures() -> None:
    recorded: list[str] = []

    class _Broken(NullObserver):
        async def on_event(self, thread_id: str, event) -> None:
            raise RuntimeError("boom")

    class _Good(NullObserver):
        async def on_event(self, thread_id: str, event) -> None:
            recorded.append(thread_id)

    comp = CompositeObserver([_Broken(), _Good()])
    await comp.on_event("t1", TurnStartEvent(thread_id="t1", user_message_id="m1"))
    assert recorded == ["t1"]
