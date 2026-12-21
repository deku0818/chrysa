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


async def test_context_injector_xml_state_and_transient_none() -> None:
    current: dict[str, str | None] = {"env": "workspace: /a", "memory": "pref: concise"}

    class _EnvProvider:
        key = "env"
        tag = "env"

        async def provide(self, ctx: HookContext) -> str | None:
            return current["env"]

    class _MemoryProvider:
        key = "memory"
        tag = "memory"

        async def provide(self, ctx: HookContext) -> str | None:
            return current["memory"]

    injector = ContextInjector([_EnvProvider(), _MemoryProvider()])
    ctx = HookContext(event="UserPromptSubmit", thread_id="t1")

    m1 = await injector.inject(UserMessage.from_content("first"), [], ctx)
    assert m1.content == (TextBlock("first"),)
    assert m1.injected == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<memory>\npref: concise\n</memory>"),
    )
    assert m1.wire_content == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<memory>\npref: concise\n</memory>"),
        TextBlock("first"),
    )
    assert "env" in m1.meta[CTX_DIGEST_KEY]
    assert "memory" in m1.meta[CTX_DIGEST_KEY]

    m2 = await injector.inject(UserMessage.from_content("second"), [m1], ctx)
    assert m2.content == (TextBlock("second"),)
    assert m2.injected == ()
    assert m2.meta[CTX_DIGEST_KEY] == m1.meta[CTX_DIGEST_KEY]

    current["env"] = "   "
    current["memory"] = "pref: detailed"
    m3 = await injector.inject(UserMessage.from_content("third"), [m1, m2], ctx)
    assert m3.content == (TextBlock("third"),)
    assert m3.injected == (TextBlock("<memory>\npref: detailed\n</memory>"),)
    assert m3.meta[CTX_DIGEST_KEY]["env"] == m1.meta[CTX_DIGEST_KEY]["env"]
    assert m3.meta[CTX_DIGEST_KEY]["memory"] != m1.meta[CTX_DIGEST_KEY]["memory"]

    current["env"] = "workspace: /a"
    m4 = await injector.inject(UserMessage.from_content("fourth"), [m1, m2, m3], ctx)
    assert m4.content == (TextBlock("fourth"),)
    assert m4.injected == ()

    m5 = await injector.inject(UserMessage.from_content("fifth"), [], ctx)
    assert m5.content == (TextBlock("fifth"),)
    assert m5.injected == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<memory>\npref: detailed\n</memory>"),
    )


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


async def test_shell_hook_respects_cwd(tmp_path) -> None:
    import sys

    sub = tmp_path / "proj"
    sub.mkdir()
    script = (
        "import json, os; "
        "print(json.dumps({'additionalContext': os.path.realpath(os.getcwd())}))"
    )
    hook = ShellHook([sys.executable, "-c", script], cwd=str(sub))
    res = await hook.execute(HookContext(event="Stop", thread_id="t1"))
    assert isinstance(res, HookAdditionalContext)
    assert res.text == str(sub.resolve())


async def test_dispatch_collect_short_circuits_on_hook_block() -> None:
    seen: list[str] = []
    registry = HookRegistry()
    registry.register(
        "UserPromptSubmit", lambda ctx: (seen.append("a"), HookBlock("nope"))[1]
    )
    registry.register(
        "UserPromptSubmit",
        lambda ctx: (seen.append("b"), HookAdditionalContext("late"))[1],
    )
    results = await registry.dispatch_collect(
        HookContext(event="UserPromptSubmit", thread_id="t1")
    )
    assert seen == ["a"]
    assert results == [HookBlock("nope")]


async def test_context_injector_preserves_existing_injected_blocks() -> None:
    class _EnvProvider:
        key = "env"
        tag = "env"

        async def provide(self, ctx: HookContext) -> str | None:
            return "workspace: /proj"

    injector = ContextInjector([_EnvProvider()])
    ctx = HookContext(event="UserPromptSubmit", thread_id="t1")
    base = UserMessage.from_content(
        "hi", injected="<attached-file>a.txt</attached-file>"
    )
    first = await injector.inject(base, [], ctx)
    assert [b.text for b in first.injected if isinstance(b, TextBlock)] == [
        "<env>\nworkspace: /proj\n</env>",
        "<attached-file>a.txt</attached-file>",
    ]

    second = await injector.inject(UserMessage.from_content("next"), [first], ctx)
    assert second.injected == ()
