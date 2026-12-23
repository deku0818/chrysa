from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Literal, assert_never

from chrysa.compact.base import BaseCompactor, active_messages
from chrysa.hooks.dispatch import HookRegistry
from chrysa.hooks.inject import apply_hook_additions, build_hook_reminders
from chrysa.hooks.schema import HookBlock, HookContext, HookEvent
from chrysa.interaction.base import (
    Allow,
    AllowAllAuthorizer,
    Ask,
    Deny,
    InteractionChannel,
    ToolAuthorizer,
)
from chrysa.interaction.durable import DurableInteractionChannel
from chrysa.llm.base import (
    BaseModelClient,
    ModelCompletedEvent,
    ModelError,
    ModelRequest,
    PromptTooLongError,
    RateLimitError,
    TransientModelError,
)
from chrysa.observability.base import CompositeObserver, NullObserver, RunObserver
from chrysa.runner.config import RunContext, RunnerConfig, RunResult
from chrysa.stores.base import BaseSessionStore, SessionRecord
from chrysa.stores.memory import InMemorySessionStore
from chrysa.tools.base import Tool, ToolContext, ToolProvider, ToolResult
from chrysa.tools.registry import ToolRegistry
from chrysa.tools.truncation import OverflowSink, truncate_tool_batch
from chrysa.types._sentinel import UNSET, Unset
from chrysa.types.events import (
    CompactedEvent,
    CompactEndEvent,
    CompactStartEvent,
    ErrorEvent,
    InteractionRequestedEvent,
    InteractionResolvedEvent,
    InterjectionEvent,
    OutputTruncatedEvent,
    RollbackReason,
    RunPausedEvent,
    RuntimeEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    TurnEndEvent,
    TurnRollbackEvent,
    TurnStartEvent,
)
from chrysa.types.interaction import (
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)
from chrysa.types.messages import (
    SYNTHETIC_META_KEY,
    AssistantMessage,
    ContentBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from chrysa.types.xml import REMINDER_TAG, wrap_tag


@dataclass(frozen=True)
class _CallResult:
    result: ToolResult
    executed: bool = False
    stop: bool = False
    rejected_by_user: bool = False


@dataclass(frozen=True)
class _Ask:
    channel: InteractionChannel
    request: InteractionRequest


Emit = Callable[[RuntimeEvent], Awaitable[None]]
CallOutcome = _CallResult | PauseSignal
InteractionSpec = InteractionChannel | Literal["durable"] | None
ObserverSpec = RunObserver | Sequence[RunObserver] | None
ToolSource = ToolRegistry | ToolProvider | Sequence[Tool]
_HALTING = (RunPausedEvent, TurnEndEvent)


def _normalize_tools(tools: ToolSource) -> ToolRegistry:
    if isinstance(tools, ToolRegistry):
        return tools
    if isinstance(tools, ToolProvider):
        reg = ToolRegistry()
        reg.register_provider("default", tools)
        return reg
    return ToolRegistry(tools)


def _resolve_workspace(session: SessionRecord | None, ctx: RunContext) -> str:
    if ctx.workspace is not None:
        return ctx.workspace
    return session.workspace if session is not None else ""


def _normalize_observer(observer: ObserverSpec) -> RunObserver:
    if observer is None:
        return NullObserver()
    if isinstance(observer, RunObserver):
        return observer
    items = list(observer)
    if not items:
        return NullObserver()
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


def _last_assistant(messages: Sequence[Message]) -> AssistantMessage | None:
    for msg in reversed(messages):
        if isinstance(msg, AssistantMessage):
            return msg
    return None


def _dangling_tool_calls(messages: Sequence[Message]) -> list[ToolCall]:
    answered: set[str] = set()
    idx = len(messages) - 1
    while idx >= 0 and isinstance(messages[idx], ToolResultMessage):
        answered.add(messages[idx].tool_call_id)
        idx -= 1
    if idx < 0 or not isinstance(messages[idx], AssistantMessage):
        return []
    return [tc for tc in messages[idx].tool_calls if tc.id not in answered]


def _is_malformed_call(call: ToolCall) -> bool:
    return not call.id.strip() or not call.name.strip()


def _result_message(call: ToolCall, result: ToolResult) -> ToolResultMessage:
    return ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=result.content,
        is_error=result.is_error,
        meta=result.meta,
    )


def _interaction_answer(
    pending: PendingInteraction, response: InteractionResponse
) -> ToolResult:
    if pending.stage == "authorize":
        return ToolResult.error(
            str(response.data.get("reason") or "Tool execution denied by user.")
        )
    if "answer" in response.data:
        answer = str(response.data["answer"])
    elif response.data:
        answer = json.dumps(response.data, ensure_ascii=False)
    else:
        answer = response.decision
    return ToolResult.text(answer, is_error=response.decision == "cancel")


def _interrupted_reply(
    text: Sequence[str], thinking: Sequence[str], origin: tuple[str, ...]
) -> AssistantMessage | None:
    blocks: list[ContentBlock] = []
    if thinking:
        blocks.append(ThinkingBlock(text="".join(thinking)))
    if text:
        blocks.append(TextBlock("".join(text)))
    if not blocks:
        return None
    return AssistantMessage(
        content=tuple(blocks),
        finish_reason="cancelled",
        origin=origin,
        interrupted=True,
    )


def _rejected(
    call: ToolCall, reply: InteractionResponse, decision: str | None = None
) -> _CallResult:
    dec = decision if decision is not None else reply.decision
    return _CallResult(
        ToolResult.error(
            str(reply.data.get("reason") or f"Tool '{call.name}' rejected ({dec}).")
        ),
        stop=reply.stop,
        rejected_by_user=True,
    )


def _drain_interjections(session_id: str, ctx: RunContext) -> InterjectionEvent | None:
    interjections = ctx.inbox.drain() if ctx.inbox is not None else []
    if not interjections:
        return None
    return InterjectionEvent(session_id=session_id, messages=tuple(interjections))


def _add_usage(total: Usage | None, delta: Usage | None) -> Usage | None:
    if delta is None:
        return total
    return delta if total is None else total + delta


def _compute_retry_delay(
    err: TransientModelError, cfg: RunnerConfig, attempt: int
) -> float | None:
    if err.retry_after is not None:
        return err.retry_after if err.retry_after <= cfg.retry_max_delay else None
    cap = min(cfg.retry_delay * (2 ** (attempt - 1)), cfg.retry_max_delay)
    return random.uniform(cap * 0.5, cap) if cap > 0 else 0.0


def _effective_output_limit(
    request: ModelRequest, message: AssistantMessage
) -> int | None:
    if request.max_tokens and request.max_tokens > 0:
        return request.max_tokens
    if message.usage and message.usage.output_tokens > 0:
        return message.usage.output_tokens
    return None


def _render_limit_prompt(template: str, limit: int | None) -> str:
    return template.replace("{limit_hint}", f"（{limit} tokens）" if limit else "")


def _turn_complete(
    session_id: str, message: AssistantMessage | None, usage: Usage | None = None
) -> TurnEndEvent:
    return TurnEndEvent(
        session_id=session_id,
        assistant_message=message,
        usage=usage,
    )


class AgentRunner:
    """Explicit async agent loop composing pluggable model, store, tools,
    hooks, authorizer, interaction channel, compactor, overflow sink, and observer.
    """

    def __init__(
        self,
        model: BaseModelClient,
        *,
        system_prompt: str | None = None,
        tools: ToolSource = (),
        store: BaseSessionStore | None = None,
        compactor: BaseCompactor | None = None,
        hooks: HookRegistry | None = None,
        authorizer: ToolAuthorizer | None = None,
        interaction: InteractionSpec = None,
        overflow_sink: OverflowSink | None = None,
        observer: ObserverSpec = None,
        config: RunnerConfig | None = None,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.tools: ToolRegistry = _normalize_tools(tools)
        self.store: BaseSessionStore = store or InMemorySessionStore()
        self.compactor = compactor
        self.hooks = hooks or HookRegistry()
        self.authorizer: ToolAuthorizer = authorizer or AllowAllAuthorizer()
        self._interaction_spec: InteractionSpec = interaction
        self.interaction: InteractionChannel | None = _resolve_interaction(
            interaction, self.store
        )
        self.overflow_sink = overflow_sink
        self.observer: RunObserver = _normalize_observer(observer)
        self.config: RunnerConfig = config or RunnerConfig()

    def override(
        self,
        *,
        model: BaseModelClient | Unset = UNSET,
        system_prompt: str | Unset | None = UNSET,
        tools: ToolSource | Unset = UNSET,
        store: BaseSessionStore | Unset = UNSET,
        compactor: BaseCompactor | Unset | None = UNSET,
        hooks: HookRegistry | Unset | None = UNSET,
        authorizer: ToolAuthorizer | Unset | None = UNSET,
        interaction: InteractionSpec | Unset = UNSET,
        overflow_sink: OverflowSink | Unset | None = UNSET,
        observer: ObserverSpec | Unset = UNSET,
        config: RunnerConfig | Unset = UNSET,
    ) -> AgentRunner:
        """Derive a lightweight runner view with only the specified fields replaced."""
        return AgentRunner(
            self.model if isinstance(model, Unset) else model,
            system_prompt=(
                self.system_prompt
                if isinstance(system_prompt, Unset)
                else system_prompt
            ),
            tools=self.tools if isinstance(tools, Unset) else tools,
            store=self.store if isinstance(store, Unset) else store,
            compactor=self.compactor if isinstance(compactor, Unset) else compactor,
            hooks=self.hooks if isinstance(hooks, Unset) else hooks,
            authorizer=(
                self.authorizer if isinstance(authorizer, Unset) else authorizer
            ),
            interaction=(
                self._interaction_spec
                if isinstance(interaction, Unset)
                else interaction
            ),
            overflow_sink=(
                self.overflow_sink
                if isinstance(overflow_sink, Unset)
                else overflow_sink
            ),
            observer=self.observer if isinstance(observer, Unset) else observer,
            config=self.config if isinstance(config, Unset) else config,
        )

    # ── Public API ──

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
            workspace = _resolve_workspace(session, ctx)
            if session is None:
                await self.hooks.dispatch_collect(
                    self._hook_ctx("SessionStart", session_id, workspace, (), ctx)
                )
            else:
                await self._recover_stale_state(session_id)

            if user_input is None:
                await self._sync_workspace(session, ctx)
                yield await self._emit(
                    session_id,
                    TurnStartEvent(session_id=session_id, user_message_id=""),
                )
                async for ev in self._run_loop(session_id, workspace, ctx):
                    yield ev
                return

            if isinstance(user_input, str):
                batch = [UserMessage.from_content(user_input)]
            elif isinstance(user_input, UserMessage):
                batch = [user_input]
            else:
                batch = list(user_input)
                if not batch:
                    raise ValueError("user_input sequence must not be empty")
            leading, user_msg = batch[:-1], batch[-1]

            history = await self._active(session_id)
            submit_ctx = self._hook_ctx(
                "UserPromptSubmit",
                session_id,
                workspace,
                (*history, *leading, user_msg),
                ctx,
            )
            results = await self.hooks.dispatch_collect(submit_ctx)
            block = next((r for r in results if isinstance(r, HookBlock)), None)
            if block is not None:
                yield await self._emit(
                    session_id,
                    ErrorEvent(
                        message=block.reason or "Blocked by hook", code="hook_blocked"
                    ),
                )
                yield await self._emit(session_id, _turn_complete(session_id, None))
                return

            candidate_msg = apply_hook_additions(
                user_msg, results, (*history, *leading)
            )

            compacted = False
            initial_usage: Usage | None = None
            async for ev in self._compact(
                session_id,
                workspace,
                ctx,
                force=False,
                pending=(*leading, candidate_msg),
            ):
                if isinstance(ev, CompactedEvent):
                    compacted = True
                    initial_usage = _add_usage(initial_usage, ev.usage)
                yield ev

            if compacted:
                post_history = await self._active(session_id)
                final_msg = apply_hook_additions(
                    user_msg, results, (*post_history, *leading)
                )
            else:
                final_msg = candidate_msg

            await self.store.append_messages(
                session_id,
                [*leading, final_msg],
                workspace=ctx.workspace,
            )
            yield await self._emit(
                session_id,
                TurnStartEvent(session_id=session_id, user_message_id=final_msg.id),
            )
            async for ev in self._run_loop(
                session_id,
                workspace,
                ctx,
                skip_initial_compact=True,
                initial_usage=initial_usage,
            ):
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
            session = await self.store.get_session(session_id)
            workspace = await self._sync_workspace(session, ctx)

            pending = await self.store.get_pending(session_id, interaction_id)
            if pending is None:
                raise ValueError(
                    f"No pending interaction {interaction_id!r} for session {session_id!r}"
                )
            await self.store.clear_pending(session_id, interaction_id)
            yield await self._emit(
                session_id,
                InteractionResolvedEvent(
                    interaction_id=interaction_id, decision=response.decision
                ),
            )

            active = await self._active(session_id)
            dangling = _dangling_tool_calls(active)
            call = next((tc for tc in dangling if tc.id == pending.tool_call_id), None)
            last_assistant = _last_assistant(active)

            if response.stop:
                await self.store.clear_pending(session_id)
                if dangling:
                    stopped_calls = [
                        (
                            tc,
                            _interaction_answer(pending, response)
                            if tc.id == pending.tool_call_id
                            else ToolResult.error("Turn stopped."),
                        )
                        for tc in dangling
                    ]
                    async for ev in self._persist_tool_results(
                        session_id, stopped_calls
                    ):
                        yield ev
                yield await self._emit(
                    session_id, _turn_complete(session_id, last_assistant)
                )
                return

            if call is not None:
                if pending.stage == "authorize" and response.approved:
                    halted = False
                    async for ev in self._run_tools(
                        session_id,
                        [call],
                        workspace,
                        ctx,
                        authorized=True,
                        assistant_message=last_assistant,
                    ):
                        halted = halted or isinstance(ev, _HALTING)
                        yield ev
                    if halted:
                        return
                else:
                    raw_answer = _interaction_answer(pending, response)
                    async for ev in self._persist_tool_results(
                        session_id, [(call, raw_answer)]
                    ):
                        yield ev

            still_pending = await self.store.list_pending(session_id)
            if still_pending:
                yield await self._emit(
                    session_id,
                    RunPausedEvent(session_id=session_id, pending=still_pending[0]),
                )
                return

            remaining = _dangling_tool_calls(await self._active(session_id))
            if remaining:
                halted = False
                async for ev in self._run_tools(
                    session_id,
                    remaining,
                    workspace,
                    ctx,
                    assistant_message=last_assistant,
                ):
                    halted = halted or isinstance(ev, _HALTING)
                    yield ev
                if halted:
                    return

            if (
                pending.stage == "authorize"
                and not response.approved
                and last_assistant is not None
                and len(last_assistant.tool_calls) == 1
            ):
                yield await self._emit(
                    session_id, _turn_complete(session_id, last_assistant)
                )
                return

            async for ev in self._run_loop(session_id, workspace, ctx):
                yield ev

    async def _collect_result(
        self,
        session_id: str,
        stream: AsyncIterator[RuntimeEvent],
        ctx: RunContext,
    ) -> RunResult:
        events: list[RuntimeEvent] = []
        ended: TurnEndEvent | None = None
        paused: PendingInteraction | None = None
        try:
            async for ev in stream:
                events.append(ev)
                if isinstance(ev, TurnEndEvent):
                    ended = ev
                elif isinstance(ev, RunPausedEvent):
                    paused = ev.pending
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()
        return RunResult(
            session_id=session_id,
            assistant_message=ended.assistant_message if ended else None,
            paused=paused,
            drained=ctx.drain_token is not None and ctx.drain_token.is_draining,
            usage=ended.usage if ended else None,
            events=tuple(events),
        )

    async def run_to_completion(
        self,
        session_id: str,
        user_input: str | UserMessage | Sequence[UserMessage] | None = None,
        *,
        context: RunContext | None = None,
    ) -> RunResult:
        ctx = context or RunContext()
        return await self._collect_result(
            session_id,
            self.run(session_id, user_input, context=ctx),
            ctx,
        )

    async def resume_to_completion(
        self,
        session_id: str,
        interaction_id: str,
        response: InteractionResponse,
        *,
        context: RunContext | None = None,
    ) -> RunResult:
        ctx = context or RunContext()
        return await self._collect_result(
            session_id,
            self.resume(session_id, interaction_id, response, context=ctx),
            ctx,
        )

    async def compact(
        self,
        session_id: str,
        *,
        context: RunContext | None = None,
    ) -> CompactedEvent | None:
        """Offline manual compaction entry point (bypasses token threshold)."""
        ctx = context or RunContext()
        async with self.store.acquire_session(session_id):
            session = await self.store.get_session(session_id)
            workspace = await self._sync_workspace(session, ctx)
            compacted: CompactedEvent | None = None
            async for ev in self._compact(session_id, workspace, ctx, force=True):
                if isinstance(ev, CompactedEvent):
                    compacted = ev
            return compacted

    # ── Shared helpers ──

    async def _sync_workspace(
        self, session: SessionRecord | None, ctx: RunContext
    ) -> str:
        workspace = _resolve_workspace(session, ctx)
        if (
            session is not None
            and ctx.workspace is not None
            and ctx.workspace != session.workspace
        ):
            await self.store.upsert_session(replace(session, workspace=ctx.workspace))
        return workspace

    async def _emit(self, session_id: str, event: RuntimeEvent) -> RuntimeEvent:
        await self.observer.on_event(session_id, event)
        return event

    async def _active(self, session_id: str) -> list[Message]:
        return active_messages(await self.store.load_active_context(session_id))

    def _hook_ctx(
        self,
        event: HookEvent,
        session_id: str,
        workspace: str,
        messages: Sequence[Message],
        ctx: RunContext,
        payload: dict[str, Any] | None = None,
    ) -> HookContext:
        return HookContext(
            event=event,
            session_id=session_id,
            workspace=workspace,
            messages=tuple(messages),
            payload=dict(payload or {}),
            state=ctx.state,
        )

    def _build_request(
        self, messages: Sequence[Message], tools: Sequence[Tool]
    ) -> ModelRequest:
        return self.model.resolve_request(
            ModelRequest(
                messages=tuple(messages),
                system_prompt=self.system_prompt,
                tools=tuple(t.to_spec() for t in tools),
            )
        )

    async def _recover_stale_state(self, session_id: str) -> None:
        dangling = _dangling_tool_calls(await self._active(session_id))
        if not dangling:
            return
        await self.store.clear_pending(session_id)
        await self.store.append_messages(
            session_id,
            [
                ToolResultMessage.from_content(
                    tc.id,
                    tc.name,
                    "Previous run ended before this tool call completed.",
                    is_error=True,
                    meta={SYNTHETIC_META_KEY: True},
                )
                for tc in dangling
            ],
        )

    # ── Compaction ──

    async def _compact(
        self,
        session_id: str,
        workspace: str,
        ctx: RunContext,
        *,
        force: bool,
        pending: Sequence[Message] = (),
    ) -> AsyncIterator[RuntimeEvent]:
        if self.compactor is None:
            return
        active = await self.store.load_active_context(session_id)
        if not active.tail or not self.compactor.should_compact(
            active, model=self.model, pending=pending, force=force
        ):
            return
        yield await self._emit(
            session_id, CompactStartEvent(session_id=session_id, force=force)
        )
        base_request = self._build_request((), await self.tools.get_tools())
        cfg = self.config
        record = None
        for attempt in range(cfg.max_retries + 1):
            try:
                record = await self.compactor.compact(
                    active, model=self.model, base_request=base_request, force=force
                )
                break
            except Exception as exc:
                await self.observer.on_error(session_id, exc)
                if (
                    isinstance(exc, TransientModelError)
                    and attempt < cfg.max_retries
                    and (delay := _compute_retry_delay(exc, cfg, attempt + 1))
                    is not None
                ):
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                yield await self._emit(
                    session_id, CompactEndEvent(session_id=session_id, ok=False)
                )
                return
        if record is not None:
            compact_results = await self.hooks.dispatch_collect(
                self._hook_ctx("Compact", session_id, workspace, (), ctx)
            )
            if compact_results:
                record = replace(
                    record,
                    message=apply_hook_additions(record.message, compact_results, ()),
                )
            await self.store.save_compaction(session_id, record)
            yield await self._emit(
                session_id,
                CompactedEvent(
                    up_to_seq=record.up_to_seq,
                    message_id=record.message.id,
                    usage=record.usage,
                ),
            )
        yield await self._emit(
            session_id,
            CompactEndEvent(
                session_id=session_id, ok=True, compacted=record is not None
            ),
        )

    # ── Main loop ──

    async def _run_loop(
        self,
        session_id: str,
        workspace: str,
        ctx: RunContext,
        *,
        skip_initial_compact: bool = False,
        initial_usage: Usage | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        cfg = self.config
        tool_truncation_reminder: str | None = None
        retries = 0
        malformed_retried = False
        ptl_retried = False
        compact_due = not skip_initial_compact
        stop_hook_active = False
        last: AssistantMessage | None = None
        total_usage: Usage | None = initial_usage

        for _ in range(cfg.max_iterations):
            if ctx.drain_token is not None and ctx.drain_token.is_draining:
                yield await self._emit(
                    session_id, _turn_complete(session_id, last, total_usage)
                )
                return

            if compact_due:
                compact_due = False
                async for ev in self._compact(session_id, workspace, ctx, force=False):
                    if isinstance(ev, CompactedEvent):
                        total_usage = _add_usage(total_usage, ev.usage)
                    yield ev

            tools = await self.tools.get_tools()
            messages = await self._active(session_id)
            if tool_truncation_reminder is not None:
                messages.append(
                    UserMessage.synthetic(
                        wrap_tag(REMINDER_TAG, tool_truncation_reminder)
                    )
                )
            request = self._build_request(messages, tools)

            await self.observer.on_model_start(session_id, request)
            text: list[str] = []
            thinking: list[str] = []
            completed: AssistantMessage | None = None
            try:
                async for ev in self.model.stream(request):
                    if isinstance(ev, ModelCompletedEvent):
                        completed = ev.message
                        continue
                    if isinstance(ev, TextDeltaEvent):
                        text.append(ev.delta)
                    elif isinstance(ev, ThinkingDeltaEvent):
                        thinking.append(ev.delta)
                    yield await self._emit(session_id, ev)
            except PromptTooLongError as err:
                await self.observer.on_error(session_id, err)
                if not ptl_retried:
                    compacted = False
                    async for ev in self._compact(
                        session_id, workspace, ctx, force=True
                    ):
                        if isinstance(ev, CompactedEvent):
                            compacted = True
                            total_usage = _add_usage(total_usage, ev.usage)
                        yield ev
                    if compacted:
                        ptl_retried = True
                        continue
                yield await self._emit(
                    session_id, ErrorEvent(message=str(err), code="prompt_too_long")
                )
                raise
            except TransientModelError as err:
                await self.observer.on_error(session_id, err)
                if (
                    retries < cfg.max_retries
                    and (delay := _compute_retry_delay(err, cfg, retries + 1))
                    is not None
                ):
                    retries += 1
                    reason: RollbackReason = (
                        "rate_limit"
                        if isinstance(err, RateLimitError)
                        else "transient_error"
                    )
                    yield await self._emit(
                        session_id,
                        TurnRollbackEvent(reason=reason, attempt=retries, delay=delay),
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                yield await self._emit(
                    session_id,
                    ErrorEvent(message=str(err), code=err.code or type(err).__name__),
                )
                raise
            except asyncio.CancelledError:
                partial = _interrupted_reply(text, thinking, self.model.origin)
                if partial is not None:
                    await self.store.append_messages(session_id, [partial])
                raise
            except Exception as exc:
                await self.observer.on_error(session_id, exc)
                yield await self._emit(
                    session_id, ErrorEvent(message=str(exc), code=type(exc).__name__)
                )
                raise

            if completed is None:
                raise ModelError("Model stream ended without a ModelCompletedEvent")
            ptl_retried = False
            retries = 0
            total_usage = _add_usage(total_usage, completed.usage)
            await self.observer.on_model_end(session_id, completed)

            if completed.finish_reason == "length":
                limit = _effective_output_limit(request, completed)
                if completed.tool_calls:
                    if tool_truncation_reminder is None:
                        tool_truncation_reminder = _render_limit_prompt(
                            cfg.tool_truncation_prompt, limit
                        )
                        yield await self._emit(
                            session_id,
                            TurnRollbackEvent(reason="tool_call_truncated", attempt=1),
                        )
                        continue
                    yield await self._emit(
                        session_id,
                        TurnRollbackEvent(reason="tool_call_truncated", attempt=2),
                    )
                    yield await self._emit(
                        session_id,
                        ErrorEvent(
                            message="Tool call exceeded output token limit after retry",
                            code="tool_call_truncated",
                        ),
                    )
                    yield await self._emit(
                        session_id, _turn_complete(session_id, last, total_usage)
                    )
                    return

                tool_truncation_reminder = None
                last = completed
                continue_msg = UserMessage.synthetic(
                    wrap_tag(
                        REMINDER_TAG,
                        _render_limit_prompt(cfg.continue_prompt, limit),
                    )
                )
                await self.store.append_messages(session_id, [completed, continue_msg])
                yield await self._emit(
                    session_id,
                    OutputTruncatedEvent(message=completed, max_tokens=limit),
                )
                continue

            tool_truncation_reminder = None

            if any(_is_malformed_call(tc) for tc in completed.tool_calls):
                if not malformed_retried:
                    malformed_retried = True
                    yield await self._emit(
                        session_id, TurnRollbackEvent(reason="malformed_tool_call")
                    )
                    continue
                completed = replace(
                    completed,
                    tool_calls=tuple(
                        tc for tc in completed.tool_calls if not _is_malformed_call(tc)
                    ),
                )

            malformed_retried = False
            last = completed
            await self.store.append_messages(session_id, [completed])
            compact_due = True

            if not completed.tool_calls:
                interjection = _drain_interjections(session_id, ctx)
                if interjection is not None:
                    await self.store.append_messages(
                        session_id, list(interjection.messages)
                    )
                    yield await self._emit(session_id, interjection)
                    continue
                active_now = await self._active(session_id)
                stop = await self.hooks.dispatch_first(
                    self._hook_ctx(
                        "Stop",
                        session_id,
                        workspace,
                        active_now,
                        ctx,
                        {"stop_hook_active": stop_hook_active},
                    )
                )
                if isinstance(stop, HookBlock):
                    stop_hook_active = True
                    reason = stop.reason.strip() or "Stop blocked by hook. Continue."
                    await self.store.append_messages(
                        session_id,
                        [UserMessage.synthetic(wrap_tag(REMINDER_TAG, reason))],
                    )
                    continue
                reminders = build_hook_reminders([stop], active_now)
                if reminders:
                    stop_hook_active = True
                    await self.store.append_messages(session_id, reminders)
                    continue
                yield await self._emit(
                    session_id, _turn_complete(session_id, completed, total_usage)
                )
                return

            halted = False
            async for ev in self._run_tools(
                session_id,
                completed.tool_calls,
                workspace,
                ctx,
                assistant_message=completed,
                total_usage=total_usage,
            ):
                halted = halted or isinstance(ev, _HALTING)
                yield ev
            if halted:
                return

            active_after_tools = await self._active(session_id)
            post = await self.hooks.dispatch_collect(
                self._hook_ctx(
                    "PostToolUse",
                    session_id,
                    workspace,
                    active_after_tools,
                    ctx,
                    {
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in completed.tool_calls
                        ]
                    },
                )
            )
            interjection = _drain_interjections(session_id, ctx)
            follow_ups = [
                *build_hook_reminders(post, active_after_tools),
                *(interjection.messages if interjection is not None else ()),
            ]
            if follow_ups:
                await self.store.append_messages(session_id, follow_ups)
            if interjection is not None:
                yield await self._emit(session_id, interjection)

        yield await self._emit(
            session_id,
            ErrorEvent(
                message=f"Reached max_iterations ({cfg.max_iterations})",
                code="max_iterations",
            ),
        )
        yield await self._emit(
            session_id, _turn_complete(session_id, last, total_usage)
        )

    # ── Tool execution ──

    async def _persist_tool_results(
        self,
        session_id: str,
        completed: Sequence[tuple[ToolCall, ToolResult]],
    ) -> AsyncIterator[RuntimeEvent]:
        if not completed:
            return
        truncated = await truncate_tool_batch(
            [(call.name, call.id, res) for call, res in completed],
            tool_max_bytes=self.config.tool_max_bytes,
            round_max_bytes=self.config.round_max_bytes,
            sink=self.overflow_sink,
        )
        results = [
            _result_message(call, res)
            for (call, _), res in zip(completed, truncated, strict=True)
        ]
        await self.store.append_messages(session_id, results)
        for (call, _), msg in zip(completed, results, strict=True):
            await self.observer.on_tool_end(session_id, call, msg)
            yield await self._emit(
                session_id,
                ToolCallEndEvent(tool_call_id=call.id, tool_name=call.name, result=msg),
            )

    async def _run_tools(
        self,
        session_id: str,
        calls: Sequence[ToolCall],
        workspace: str,
        ctx: RunContext,
        *,
        authorized: bool = False,
        assistant_message: AssistantMessage | None = None,
        total_usage: Usage | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        """Execute a batch concurrently, persist results in call order, and emit
        RunPausedEvent for suspension or TurnEndEvent when user interaction halts the turn."""
        tool_map = {t.name: t for t in await self.tools.get_tools()}
        history = tuple(await self._active(session_id))
        queue: asyncio.Queue[RuntimeEvent | None] = asyncio.Queue()
        sem = (
            asyncio.Semaphore(self.config.max_tool_concurrency)
            if self.config.max_tool_concurrency is not None
            else None
        )

        async def invoke_call(call: ToolCall) -> CallOutcome:
            async with sem if sem is not None else nullcontext():
                await queue.put(
                    ToolCallStartEvent(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        arguments=call.arguments,
                    )
                )
                return await self._invoke(session_id, call, tool_map, ctx, queue.put)

        async def run_one(call: ToolCall) -> CallOutcome:
            if not authorized:
                gate = await self._authorize(
                    session_id, call, workspace, history, ctx, queue.put
                )
                if gate is not None:
                    return gate
            return await invoke_call(call)

        async def run_batched() -> list[CallOutcome]:
            gates = await asyncio.gather(
                *(
                    self._check_gate(session_id, c, workspace, history, ctx)
                    for c in calls
                )
            )
            outcomes: dict[int, CallOutcome] = {}
            approval_batch: list[tuple[int, ToolCall, _Ask]] = []
            tasks: list[Awaitable[list[tuple[int, CallOutcome]]]] = []

            async def _run_allowed(
                idx: int, call: ToolCall
            ) -> list[tuple[int, CallOutcome]]:
                return [(idx, await invoke_call(call))]

            async def _run_other_ask(
                idx: int, call: ToolCall, ask: _Ask
            ) -> list[tuple[int, CallOutcome]]:
                outcome = await self._ask(
                    ask.channel, session_id, call, ask.request, queue.put
                )
                return [
                    (idx, outcome if outcome is not None else await invoke_call(call))
                ]

            for idx, (call, gate) in enumerate(zip(calls, gates, strict=True)):
                match gate:
                    case None:
                        tasks.append(_run_allowed(idx, call))
                    case _CallResult():
                        outcomes[idx] = gate
                    case _Ask(request=req):
                        if req.kind == "tool_approval":
                            approval_batch.append((idx, call, gate))
                        else:
                            tasks.append(_run_other_ask(idx, call, gate))

            async def _run_approval_batch() -> list[tuple[int, CallOutcome]]:
                _, first_call, first_ask = approval_batch[0]
                if len(approval_batch) == 1:
                    req = first_ask.request
                else:
                    merged: list[dict[str, Any]] = []
                    for _, call, ask in approval_batch:
                        items = ask.request.payload.get("tool_calls")
                        if isinstance(items, list) and items:
                            merged.extend(items)
                        else:
                            merged.append(
                                {
                                    "id": call.id,
                                    "name": call.name,
                                    "args": call.arguments,
                                }
                            )
                    req = InteractionRequest(
                        kind="tool_approval",
                        payload={"type": "tool_approval", "tool_calls": merged},
                    )
                reply = await self._interact(
                    first_ask.channel,
                    session_id,
                    PendingInteraction(
                        request=req, tool_call_id=first_call.id, stage="authorize"
                    ),
                    queue.put,
                )
                if isinstance(reply, PauseSignal):
                    return [(idx, reply) for idx, _, _ in approval_batch]
                decisions = reply.data.get("decisions")
                batch_outcomes: list[tuple[int, CallOutcome]] = []
                approved_tasks: list[Awaitable[list[tuple[int, CallOutcome]]]] = []
                for pos, (idx, call, _) in enumerate(approval_batch):
                    dec = (
                        str(decisions[pos])
                        if isinstance(decisions, list) and pos < len(decisions)
                        else reply.decision
                    )
                    if dec in ("approve", "allow"):
                        approved_tasks.append(_run_allowed(idx, call))
                    else:
                        batch_outcomes.append((idx, _rejected(call, reply, dec)))
                if approved_tasks:
                    for chunk in await asyncio.gather(*approved_tasks):
                        batch_outcomes.extend(chunk)
                return batch_outcomes

            if approval_batch:
                tasks.append(_run_approval_batch())
            if tasks:
                for chunk in await asyncio.gather(*tasks):
                    for idx, out in chunk:
                        outcomes[idx] = out
            return [outcomes[i] for i in range(len(calls))]

        async def run_all() -> list[CallOutcome]:
            try:
                if (
                    not authorized
                    and self.config.batch_tool_approvals
                    and self.interaction is not None
                ):
                    return await run_batched()
                return await asyncio.gather(*(run_one(c) for c in calls))
            finally:
                await queue.put(None)

        task = asyncio.create_task(run_all())
        try:
            while (ev := await queue.get()) is not None:
                yield await self._emit(session_id, ev)
            outcomes = await task
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

        completed = [
            (call, out)
            for call, out in zip(calls, outcomes, strict=True)
            if isinstance(out, _CallResult)
        ]
        async for ev in self._persist_tool_results(
            session_id, [(call, out.result) for call, out in completed]
        ):
            yield ev

        pause = next((out for out in outcomes if isinstance(out, PauseSignal)), None)
        if pause is not None:
            yield await self._emit(
                session_id, RunPausedEvent(session_id=session_id, pending=pause.pending)
            )
            return

        call_results = [out for _, out in completed]
        stopped = any(out.stop for out in call_results) or (
            not any(out.executed for out in call_results)
            and any(out.rejected_by_user for out in call_results)
        )
        if stopped:
            yield await self._emit(
                session_id,
                _turn_complete(session_id, assistant_message, total_usage),
            )

    def _tool_ctx(
        self,
        session_id: str,
        call: ToolCall,
        ctx: RunContext,
        request_interaction: Callable[
            [InteractionRequest], Awaitable[InteractionResponse | PauseSignal]
        ]
        | None = None,
    ) -> ToolContext:
        return ToolContext(
            session_id=session_id,
            tool_call_id=call.id,
            tool_args=dict(ctx.tool_args),
            state=ctx.state,
            request_interaction=request_interaction,
        )

    async def _interact(
        self,
        channel: InteractionChannel,
        session_id: str,
        pending: PendingInteraction,
        emit: Emit,
    ) -> InteractionResponse | PauseSignal:
        await emit(InteractionRequestedEvent(pending=pending))
        reply = await channel.request(session_id, pending)
        if isinstance(reply, InteractionResponse):
            await emit(
                InteractionResolvedEvent(
                    interaction_id=reply.interaction_id, decision=reply.decision
                )
            )
        return reply

    async def _check_gate(
        self,
        session_id: str,
        call: ToolCall,
        workspace: str,
        history: Sequence[Message],
        ctx: RunContext,
    ) -> _CallResult | _Ask | None:
        """Evaluate PreToolUse hook + authorizer without interacting yet."""
        hook = await self.hooks.dispatch_first(
            self._hook_ctx(
                "PreToolUse",
                session_id,
                workspace,
                history,
                ctx,
                {
                    "tool_name": call.name,
                    "tool_call_id": call.id,
                    "arguments": call.arguments,
                },
            )
        )
        if isinstance(hook, HookBlock):
            return _CallResult(
                ToolResult.error(hook.reason or f"Tool '{call.name}' blocked by hook.")
            )

        decision = await self.authorizer.authorize(
            call, self._tool_ctx(session_id, call, ctx)
        )
        match decision:
            case Allow():
                return None
            case Deny():
                return _CallResult(
                    ToolResult.error(decision.reason or f"Tool '{call.name}' denied.")
                )
            case Ask():
                if self.interaction is None:
                    return _CallResult(
                        ToolResult.error(
                            "Tool requires approval but no InteractionChannel is configured."
                        )
                    )
                return _Ask(self.interaction, decision.request)
            case _:
                assert_never(decision)

    async def _ask(
        self,
        channel: InteractionChannel,
        session_id: str,
        call: ToolCall,
        request: InteractionRequest,
        emit: Emit,
    ) -> CallOutcome | None:
        reply = await self._interact(
            channel,
            session_id,
            PendingInteraction(
                request=request,
                tool_call_id=call.id,
                stage="authorize",
            ),
            emit,
        )
        if isinstance(reply, PauseSignal):
            return reply
        if reply.approved:
            return None
        return _rejected(call, reply)

    async def _authorize(
        self,
        session_id: str,
        call: ToolCall,
        workspace: str,
        history: Sequence[Message],
        ctx: RunContext,
        emit: Emit,
    ) -> CallOutcome | None:
        """Return None when the call may run, otherwise its final outcome."""
        gate = await self._check_gate(session_id, call, workspace, history, ctx)
        match gate:
            case None:
                return None
            case _CallResult():
                return gate
            case _Ask(channel=channel, request=request):
                return await self._ask(channel, session_id, call, request, emit)

    async def _invoke(
        self,
        session_id: str,
        call: ToolCall,
        tool_map: dict[str, Tool],
        ctx: RunContext,
        emit: Emit,
    ) -> CallOutcome:
        tool = tool_map.get(call.name)
        if tool is None:
            return _CallResult(ToolResult.error(f"Unknown tool: {call.name}"))

        channel = self.interaction
        pauses: list[PauseSignal] = []
        stopped = False

        async def request_interaction(
            req: InteractionRequest,
        ) -> InteractionResponse | PauseSignal:
            nonlocal stopped
            assert channel is not None
            reply = await self._interact(
                channel,
                session_id,
                PendingInteraction(request=req, tool_call_id=call.id, stage="tool"),
                emit,
            )
            if isinstance(reply, PauseSignal):
                pauses.append(reply)
            elif reply.stop:
                stopped = True
            return reply

        await self.observer.on_tool_start(session_id, call)
        result = await tool.execute(
            call.arguments,
            self._tool_ctx(
                session_id,
                call,
                ctx,
                request_interaction if channel is not None else None,
            ),
        )
        return pauses[0] if pauses else _CallResult(result, executed=True, stop=stopped)
