from __future__ import annotations

import asyncio
import sys

import pytest

from chrysa import (
    CompositeObserver,
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookRegistry,
    HttpHook,
    InProcessInteractionChannel,
    InteractionRequest,
    InteractionResponse,
    NullObserver,
    PendingInteraction,
    ShellHook,
    TextBlock,
    TurnStartEvent,
    UserMessage,
    text_content,
)
from chrysa.hooks import (
    CTX_DIGEST_KEY,
    apply_hook_additions,
    build_hook_reminders,
    parse_wire_output,
)


async def test_hook_registry_matcher_on_decorator_and_shell_hook() -> None:
    reg = HookRegistry()

    @reg.on("PreToolUse", matcher=r"^bash$")
    def _block_bash(ctx: HookContext):
        return HookBlock(reason=f"blocked {ctx.payload['tool_name']}")

    with pytest.raises(ValueError):
        reg.register((), lambda ctx: None)
    with pytest.raises(ValueError):
        reg.on()

    hit = await reg.dispatch_first(
        HookContext(event="PreToolUse", session_id="t1", payload={"tool_name": "bash"})
    )
    assert hit == HookBlock(reason="blocked bash")

    miss = await reg.dispatch_first(
        HookContext(event="PreToolUse", session_id="t1", payload={"tool_name": "read"})
    )
    assert miss is None

    shell = ShellHook(
        [
            sys.executable,
            "-c",
            (
                "import json, sys; data = json.load(sys.stdin); "
                'print(json.dumps({"decision": "allow", '
                '"additionalContext": data["event"] + ":" + data["workspace"], '
                '"tag": "env", "key": "env"}))'
            ),
        ]
    )
    res = await shell.execute(
        HookContext(event="UserPromptSubmit", session_id="t1", workspace="/repo")
    )
    assert res == HookAdditionalContext(
        text="UserPromptSubmit:/repo", tag="env", key="env"
    )

    assert parse_wire_output(
        {"additionalContext": "plain", "tag": None}
    ) == HookAdditionalContext(text="plain", tag=None, key=None)

    assert parse_wire_output({"decision": "block", "stopReason": "nope"}) == HookBlock(
        reason="nope"
    )

    bad_json_shell = ShellHook([sys.executable, "-c", 'print("not valid json")'])
    assert (
        await bad_json_shell.execute(
            HookContext(event="UserPromptSubmit", session_id="t1")
        )
        is None
    )

    with pytest.raises(ValueError):
        ShellHook(["echo"], timeout=0)
    with pytest.raises(ValueError):
        HttpHook("https://hooks.test/run", timeout=-1.0)


async def test_hook_stateful_digest_and_transient_none() -> None:
    current: dict[str, str | None] = {"env": "workspace: /a", "memory": "pref: concise"}
    hooks = HookRegistry()

    @hooks.on("UserPromptSubmit", "Compact")
    async def _env(ctx: HookContext):
        val = current["env"]
        return HookAdditionalContext(val, tag="env", key="env") if val else None

    @hooks.on("UserPromptSubmit", "Compact")
    async def _mem(ctx: HookContext):
        val = current["memory"]
        return HookAdditionalContext(val, tag="memory", key="memory") if val else None

    ctx = HookContext(event="UserPromptSubmit", session_id="t1", workspace="/a")

    r1 = await hooks.dispatch_collect(ctx)
    m1 = apply_hook_additions(UserMessage.from_content("first"), r1, [])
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

    r2 = await hooks.dispatch_collect(ctx)
    m2 = apply_hook_additions(UserMessage.from_content("second"), r2, [m1])
    assert m2.content == (TextBlock("second"),)
    assert m2.injected == ()
    assert m2.meta[CTX_DIGEST_KEY] == m1.meta[CTX_DIGEST_KEY]

    current["env"] = "   "
    current["memory"] = "pref: detailed"
    r3 = await hooks.dispatch_collect(ctx)
    m3 = apply_hook_additions(UserMessage.from_content("third"), r3, [m1, m2])
    assert m3.content == (TextBlock("third"),)
    assert m3.injected == (TextBlock("<memory>\npref: detailed\n</memory>"),)
    assert m3.meta[CTX_DIGEST_KEY]["env"] == m1.meta[CTX_DIGEST_KEY]["env"]
    assert m3.meta[CTX_DIGEST_KEY]["memory"] != m1.meta[CTX_DIGEST_KEY]["memory"]

    current["env"] = "workspace: /a"
    r4 = await hooks.dispatch_collect(ctx)
    m4 = apply_hook_additions(UserMessage.from_content("fourth"), r4, [m1, m2, m3])
    assert m4.content == (TextBlock("fourth"),)
    assert m4.injected == ()

    compact_ctx = HookContext(event="Compact", session_id="t1", workspace="/a")
    rc = await hooks.dispatch_collect(compact_ctx)
    m5 = apply_hook_additions(UserMessage.from_content("fifth"), rc, [])
    assert m5.content == (TextBlock("fifth"),)
    assert m5.injected == (
        TextBlock("<env>\nworkspace: /a\n</env>"),
        TextBlock("<memory>\npref: detailed\n</memory>"),
    )

    rem1 = build_hook_reminders(
        [HookAdditionalContext("branch: main", tag="git", key="git")], [m5]
    )
    assert len(rem1) == 1
    assert "<git>\nbranch: main\n</git>" in text_content(rem1[0], include_injected=True)
    assert "git" in rem1[0].meta[CTX_DIGEST_KEY]
    assert "env" in rem1[0].meta[CTX_DIGEST_KEY]

    rem2 = build_hook_reminders(
        [HookAdditionalContext("branch: main", tag="git", key="git")], [m5, *rem1]
    )
    assert rem2 == []


async def test_inprocess_channel_tracks_pending_and_notifies() -> None:
    seen: list[str] = []

    async def on_req(session_id: str, pending: PendingInteraction) -> None:
        seen.append(f"{session_id}:{pending.interaction_id}")

    inproc = InProcessInteractionChannel(on_request=on_req)
    req = PendingInteraction(
        request=InteractionRequest(kind="tool_approval", payload={"tool": "bash"}),
        stage="authorize",
        tool_call_ids=("tc_0",),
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


async def test_composite_observer_isolates_failures() -> None:
    recorded: list[str] = []

    class _Broken(NullObserver):
        async def on_event(self, session_id: str, event) -> None:
            raise RuntimeError("boom")

    class _Good(NullObserver):
        async def on_event(self, session_id: str, event) -> None:
            recorded.append(session_id)

    comp = CompositeObserver([_Broken(), _Good()])
    await comp.on_event("t1", TurnStartEvent(session_id="t1", user_message_id="m1"))
    assert recorded == ["t1"]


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
        HookContext(event="UserPromptSubmit", session_id="t1")
    )
    assert seen == ["a"]
    assert results == [HookBlock("nope")]


async def test_apply_hook_additions_preserves_existing_injected_blocks() -> None:
    hooks = HookRegistry()
    hooks.register(
        ("UserPromptSubmit", "Compact"),
        lambda ctx: HookAdditionalContext(
            f"workspace: {ctx.workspace}", tag="env", key="env"
        ),
    )
    ctx = HookContext(event="UserPromptSubmit", session_id="t1", workspace="/proj")
    base = UserMessage.from_content(
        "hi", injected="<attached-file>a.txt</attached-file>"
    )
    first = apply_hook_additions(base, await hooks.dispatch_collect(ctx), [])
    assert [b.text for b in first.injected if isinstance(b, TextBlock)] == [
        "<env>\nworkspace: /proj\n</env>",
        "<attached-file>a.txt</attached-file>",
    ]

    second = apply_hook_additions(
        UserMessage.from_content("next"), await hooks.dispatch_collect(ctx), [first]
    )
    assert second.injected == ()
