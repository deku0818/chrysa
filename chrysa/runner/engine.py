from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal, TypeAlias

from chrysa.compact.base import BaseCompactor
from chrysa.compact.compactor import DEFAULT_COMPACTOR
from chrysa.hooks.dispatch import HookRegistry
from chrysa.interaction.base import InteractionChannel
from chrysa.interaction.durable import DurableInteractionChannel
from chrysa.interaction.policy import DEFAULT_TOOL_POLICY, ToolPolicy
from chrysa.llm.base import BaseModelClient
from chrysa.observability.base import (
    CompositeObserver,
    NullObserver,
    RunObserver,
)
from chrysa.runner._turn import (
    CompactCooldownTracker,
    SessionTurn,
    add_usage,
    dangling_tool_calls,
    persist_workspace,
)
from chrysa.runner.config import RunContext, RunnerConfig, RunResult
from chrysa.stores.base import BaseSessionStore, SessionRecord
from chrysa.stores.memory import MemorySessionStore
from chrysa.tools.base import Tool, ToolProvider
from chrysa.tools.offload import DEFAULT_TOOL_OFFLOADER, BaseToolOffloader
from chrysa.tools.registry import ToolRegistry
from chrysa.types import (
    SYNTHETIC_META_KEY,
    CompactedEvent,
    InteractionResponse,
    PendingInteraction,
    RunPausedEvent,
    RuntimeEvent,
    ToolResultMessage,
    TurnEndEvent,
    TurnStartEvent,
    Usage,
    UserMessage,
)
from chrysa.types._sentinel import UNSET, Unset, resolve_unset

InteractionSpec: TypeAlias = InteractionChannel | Literal["durable"] | None
ObserverSpec: TypeAlias = RunObserver | Sequence[RunObserver] | None
ToolSource: TypeAlias = ToolRegistry | ToolProvider | Sequence[Tool]


class AgentRunner:
    """Stateless async agent facade composing pluggable model, store, tools,
    hooks, tool policy, interaction channel, compactor, tool offloader, and observer.
    """

    def __init__(
        self,
        model: BaseModelClient,
        *,
        system_prompt: str | None = None,
        workspace: str | Path | None = None,
        tools: ToolSource = (),
        store: BaseSessionStore | None = None,
        compactor: BaseCompactor | None = DEFAULT_COMPACTOR,
        hooks: HookRegistry | None = None,
        tool_policy: ToolPolicy | None = None,
        interaction: InteractionSpec = None,
        offloader: BaseToolOffloader | None = DEFAULT_TOOL_OFFLOADER,
        observer: ObserverSpec = None,
        config: RunnerConfig | None = None,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.workspace: str = str(workspace) if workspace is not None else ""
        self.tools: ToolRegistry = _resolve_tools(tools)
        self.store: BaseSessionStore = store or MemorySessionStore()
        self.compactor: BaseCompactor | None = compactor
        self.hooks = hooks or HookRegistry()
        self.tool_policy: ToolPolicy = tool_policy or DEFAULT_TOOL_POLICY
        self._interaction_spec: InteractionSpec = interaction
        self.interaction: InteractionChannel | None = _resolve_interaction(
            interaction, self.store
        )
        self.offloader: BaseToolOffloader | None = offloader
        self.observer: RunObserver = _resolve_observer(observer)
        self.config: RunnerConfig = config or RunnerConfig()
        self._compact_cooldowns = CompactCooldownTracker()

    def override(
        self,
        *,
        model: BaseModelClient | Unset = UNSET,
        system_prompt: str | Unset | None = UNSET,
        workspace: str | Path | Unset | None = UNSET,
        tools: ToolSource | Unset = UNSET,
        store: BaseSessionStore | Unset = UNSET,
        compactor: BaseCompactor | Unset | None = UNSET,
        hooks: HookRegistry | Unset = UNSET,
        tool_policy: ToolPolicy | Unset | None = UNSET,
        interaction: InteractionSpec | Unset = UNSET,
        offloader: BaseToolOffloader | Unset | None = UNSET,
        observer: ObserverSpec | Unset = UNSET,
        config: RunnerConfig | Unset = UNSET,
    ) -> AgentRunner:
        """Derive a lightweight runner view with only the specified fields replaced."""
        resolved_store = resolve_unset(store, self.store)
        derived = AgentRunner(
            resolve_unset(model, self.model),
            system_prompt=resolve_unset(system_prompt, self.system_prompt),
            workspace=resolve_unset(workspace, self.workspace),
            tools=resolve_unset(tools, self.tools),
            store=resolved_store,
            compactor=resolve_unset(compactor, self.compactor),
            hooks=resolve_unset(hooks, self.hooks),
            tool_policy=resolve_unset(tool_policy, self.tool_policy),
            interaction=resolve_unset(interaction, self._interaction_spec),
            offloader=resolve_unset(offloader, self.offloader),
            observer=resolve_unset(observer, self.observer),
            config=resolve_unset(config, self.config),
        )
        if resolved_store is self.store:
            derived._compact_cooldowns = self._compact_cooldowns
        return derived

    async def run(
        self,
        session_id: str,
        user_input: str | UserMessage | Sequence[UserMessage] | None = None,
        *,
        context: RunContext | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        ctx = context or RunContext()
        async with self.store.acquire_session(session_id):
            session = await self.store.get_session(session_id)
            if session is not None and await _recover_stale_state(
                self.store, session_id
            ):
                session = await self.store.get_session(session_id)
            workspace = _resolve_workspace(session, ctx, self.workspace)
            turn = SessionTurn(self, session_id, workspace, ctx)
            if session is None:
                await self.hooks.dispatch_collect(turn.hook_ctx("SessionStart"))
            if user_input is None:
                await _sync_workspace(self.store, session, ctx, self.workspace)
            async for ev in turn.run(user_input):
                yield ev
            async for ev in self._drain_queued_turns(turn):
                yield ev

    async def resume(
        self,
        session_id: str,
        interaction_id: str,
        response: InteractionResponse,
        *,
        context: RunContext | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        ctx = context or RunContext()
        async with self.store.acquire_session(session_id):
            turn = await self._open_turn(session_id, ctx)
            async for ev in turn.resume(interaction_id, response):
                yield ev
            async for ev in self._drain_queued_turns(turn):
                yield ev

    async def run_to_completion(
        self,
        session_id: str,
        user_input: str | UserMessage | Sequence[UserMessage] | None = None,
        *,
        context: RunContext | None = None,
    ) -> RunResult:
        return await _collect_result(
            session_id, self.run(session_id, user_input, context=context), context
        )

    async def resume_to_completion(
        self,
        session_id: str,
        interaction_id: str,
        response: InteractionResponse,
        *,
        context: RunContext | None = None,
    ) -> RunResult:
        return await _collect_result(
            session_id,
            self.resume(session_id, interaction_id, response, context=context),
            context,
        )

    async def compact(
        self,
        session_id: str,
        *,
        keep_recent: bool = False,
        context: RunContext | None = None,
    ) -> CompactedEvent | None:
        """Offline manual compaction entry point (bypasses token threshold)."""
        ctx = context or RunContext()
        async with self.store.acquire_session(session_id):
            turn = await self._open_turn(session_id, ctx)
            compacted: CompactedEvent | None = None
            async for ev in turn.compact(force=True, keep_recent=keep_recent):
                if isinstance(ev, CompactedEvent):
                    compacted = ev
            return compacted

    async def _open_turn(self, session_id: str, ctx: RunContext) -> SessionTurn:
        session = await self.store.get_session(session_id)
        workspace = await _sync_workspace(self.store, session, ctx, self.workspace)
        return SessionTurn(self, session_id, workspace, ctx)

    async def _drain_queued_turns(
        self, turn: SessionTurn
    ) -> AsyncIterator[RuntimeEvent]:
        ctx = turn.ctx
        while (
            ctx.inbox is not None
            and turn.status == "completed"
            and not (ctx.drain_token is not None and ctx.drain_token.is_draining)
            and (queued := ctx.inbox.drain_queued())
        ):
            turn = SessionTurn(self, turn.session_id, turn.workspace, ctx)
            async for event in turn.run(queued):
                yield event


async def _collect_result(
    session_id: str, stream: AsyncIterator[RuntimeEvent], ctx: RunContext | None
) -> RunResult:
    events: list[RuntimeEvent] = []
    ended: TurnEndEvent | None = None
    paused: PendingInteraction | None = None
    total_usage: Usage | None = None
    try:
        async for event in stream:
            events.append(event)
            if isinstance(event, TurnStartEvent):
                ended = None
            elif isinstance(event, TurnEndEvent):
                ended = event
                total_usage = add_usage(total_usage, event.usage)
            elif isinstance(event, RunPausedEvent):
                paused = event.pending
    finally:
        if callable(aclose := getattr(stream, "aclose", None)):
            await aclose()
    return RunResult(
        session_id=session_id,
        assistant_message=ended.assistant_message if ended else None,
        paused=paused,
        drained=bool(ctx and ctx.drain_token and ctx.drain_token.is_draining),
        usage=total_usage,
        events=tuple(events),
    )


async def _recover_stale_state(store: BaseSessionStore, session_id: str) -> bool:
    dangling = dangling_tool_calls((await store.get_model_context(session_id)).messages)
    if not dangling:
        return False
    await store.clear_pending(session_id)
    await store.append_messages(
        session_id,
        [
            ToolResultMessage.from_content(
                call.id,
                call.name,
                "Previous run ended before this tool call completed.",
                is_error=True,
                meta={SYNTHETIC_META_KEY: True},
            )
            for call in dangling
        ],
    )
    return True


async def _sync_workspace(
    store: BaseSessionStore,
    session: SessionRecord | None,
    ctx: RunContext,
    default_workspace: str = "",
) -> str:
    workspace = _resolve_workspace(session, ctx, default_workspace)
    target_ws = persist_workspace(ctx, workspace)
    if session is not None and target_ws is not None and target_ws != session.workspace:
        await store.upsert_session(replace(session, workspace=target_ws))
    return workspace


def _resolve_workspace(
    session: SessionRecord | None,
    ctx: RunContext,
    default_workspace: str = "",
) -> str:
    if ctx.workspace is not None:
        return str(ctx.workspace)
    if session is not None and session.workspace:
        return session.workspace
    return default_workspace


def _resolve_tools(tools: ToolSource) -> ToolRegistry:
    if isinstance(tools, ToolRegistry):
        return tools
    if isinstance(tools, ToolProvider):
        return ToolRegistry(providers={"default": tools})
    return ToolRegistry(tools)


_NULL_OBSERVER = NullObserver()


def _resolve_observer(observer: ObserverSpec) -> RunObserver:
    if observer is None or isinstance(observer, RunObserver):
        return observer or _NULL_OBSERVER
    items = tuple(observer)
    if not items:
        return _NULL_OBSERVER
    return items[0] if len(items) == 1 else CompositeObserver(items)


def _resolve_interaction(
    spec: InteractionSpec, store: BaseSessionStore
) -> InteractionChannel | None:
    if spec is None:
        return None
    if spec == "durable":
        return DurableInteractionChannel(store)
    if isinstance(spec, str):
        raise ValueError(f"Unsupported interaction mode: {spec!r}")
    return spec
