from __future__ import annotations

import asyncio
import json
import operator
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from typing import Any, assert_never

from chrysa.compact.base import BaseCompactor, active_messages
from chrysa.hooks.dispatch import HookRegistry
from chrysa.hooks.inject import ContextInjector
from chrysa.hooks.schema import (
    HookAdditionalContext,
    HookBlock,
    HookContext,
    HookEvent,
    HookResult,
)
from chrysa.interaction.base import (
    Allow,
    AllowAllAuthorizer,
    Ask,
    Deny,
    InteractionChannel,
    ToolAuthorizer,
)
from chrysa.llm.base import (
    BaseModelClient,
    ModelCompletedEvent,
    ModelError,
    ModelRequest,
    PromptTooLongError,
    TransientModelError,
)
from chrysa.observability.base import NullObserver, RunObserver
from chrysa.runner.config import RunContext, RunOptions, RunResult
from chrysa.stores.base import BaseSessionStore
from chrysa.stores.memory import InMemorySessionStore
from chrysa.tools.base import Tool, ToolContext, ToolResult
from chrysa.tools.registry import ToolRegistry
from chrysa.tools.truncation import truncate_tool_batch, truncate_tool_result
from chrysa.types.events import (
    CompactedEvent,
    CompactEndEvent,
    CompactStartEvent,
    ErrorEvent,
    InteractionRequestedEvent,
    InteractionResolvedEvent,
    InterjectionEvent,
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
    SYNTHETIC,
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


Emit = Callable[[RuntimeEvent], Awaitable[None]]
CallOutcome = _CallResult | PauseSignal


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


def _reminders(results: Iterable[HookResult]) -> list[UserMessage]:
    return [
        UserMessage.synthetic(text, r.meta)
        for r in results
        if isinstance(r, HookAdditionalContext) and (text := r.render())
    ]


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


def _turn_complete(
    thread_id: str, message: AssistantMessage | None, usage: Usage | None = None
) -> TurnEndEvent:
    return TurnEndEvent(
        thread_id=thread_id,
        assistant_message=message,
        usage=usage if usage is not None else message.usage if message else None,
    )


class AgentRunner:
    """Explicit async agent loop composing pluggable model, store, tools,
    hooks, authorizer, interaction channel, compactor, and observer.
    """

    def __init__(
        self,
        model: BaseModelClient,
        *,
        store: BaseSessionStore | None = None,
        tools: ToolRegistry | Sequence[Tool] = (),
        hooks: HookRegistry | None = None,
        context_injector: ContextInjector | None = None,
        authorizer: ToolAuthorizer | None = None,
        interaction: InteractionChannel | None = None,
        compactor: BaseCompactor | None = None,
        observer: RunObserver | None = None,
        default_options: RunOptions | None = None,
    ) -> None:
        self.model = model
        self.store: BaseSessionStore = store or InMemorySessionStore()
        if isinstance(tools, ToolRegistry):
            self.tools = tools
        else:
            self.tools = ToolRegistry()
            self.tools.register_tools(tools)
        self.hooks = hooks or HookRegistry()
        self.context_injector = context_injector
        self.authorizer: ToolAuthorizer = authorizer or AllowAllAuthorizer()
        self.interaction = interaction
        self.compactor = compactor
        self.observer: RunObserver = observer or NullObserver()
        self.default_options = default_options or RunOptions()

    # ── Public API ──

    async def run(
        self,
        thread_id: str,
        user_input: str | UserMessage | Sequence[UserMessage] | None = None,
        *,
        options: RunOptions | None = None,
        context: RunContext | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        opts = options or self.default_options
        ctx = context or RunContext(thread_id=thread_id)
        workspace = {"workspace": ctx.workspace}

        if await self.store.get_session(thread_id) is None:
            await self.hooks.dispatch_collect(
                self._hook_ctx("SessionStart", thread_id, (), ctx, workspace)
            )
        else:
            await self._recover_stale_state(thread_id)

        if user_input is None:
            yield await self._emit(
                thread_id, TurnStartEvent(thread_id=thread_id, user_message_id="")
            )
            async for ev in self._run_loop(thread_id, opts, ctx):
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

        history = await self._active(thread_id)
        submit_ctx = self._hook_ctx(
            "UserPromptSubmit",
            thread_id,
            (*history, *leading, user_msg),
            ctx,
            workspace,
        )
        results = await self.hooks.dispatch_collect(submit_ctx)
        block = next((r for r in results if isinstance(r, HookBlock)), None)
        if block is not None:
            yield await self._emit(
                thread_id,
                ErrorEvent(
                    message=block.reason or "Blocked by hook", code="hook_blocked"
                ),
            )
            yield await self._emit(thread_id, _turn_complete(thread_id, None))
            return

        additions = [
            r for r in results if isinstance(r, HookAdditionalContext) and r.render()
        ]
        if additions:
            user_msg = replace(
                user_msg,
                injected=(
                    *(TextBlock(r.render()) for r in additions),
                    *user_msg.injected,
                ),
                meta=reduce(operator.or_, (r.meta for r in additions), user_msg.meta),
            )
        injected_msg = (
            await self.context_injector.inject(
                user_msg, (*history, *leading), submit_ctx
            )
            if self.context_injector is not None
            else user_msg
        )

        compacted = False
        async for ev in self._compact(
            thread_id, opts, ctx, force=False, pending=(*leading, injected_msg)
        ):
            compacted = compacted or isinstance(ev, CompactedEvent)
            yield ev

        final_msg = user_msg if compacted else injected_msg
        await self.store.append_messages(
            thread_id, [*leading, final_msg], workspace=ctx.workspace or None
        )
        yield await self._emit(
            thread_id, TurnStartEvent(thread_id=thread_id, user_message_id=final_msg.id)
        )
        async for ev in self._run_loop(thread_id, opts, ctx, skip_initial_compact=True):
            yield ev

    async def resume(
        self,
        thread_id: str,
        interaction_id: str,
        response: InteractionResponse,
        *,
        options: RunOptions | None = None,
        context: RunContext | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        opts = options or self.default_options
        ctx = context or RunContext(thread_id=thread_id)

        pending = await self.store.get_pending(thread_id, interaction_id)
        if pending is None:
            raise ValueError(
                f"No pending interaction {interaction_id!r} for thread {thread_id!r}"
            )
        await self.store.clear_pending(thread_id, interaction_id)
        yield await self._emit(
            thread_id,
            InteractionResolvedEvent(
                interaction_id=interaction_id, decision=response.decision
            ),
        )

        active = await self._active(thread_id)
        dangling = _dangling_tool_calls(active)
        call = next((tc for tc in dangling if tc.id == pending.tool_call_id), None)

        if response.stop:
            await self.store.clear_pending(thread_id)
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
                    thread_id, stopped_calls, opts
                ):
                    yield ev
            yield await self._emit(
                thread_id, _turn_complete(thread_id, _last_assistant(active))
            )
            return

        last_assistant = _last_assistant(active)
        if call is not None:
            if pending.stage == "authorize" and response.approved:
                halted = False
                async for ev in self._run_tools(
                    thread_id,
                    [call],
                    opts,
                    ctx,
                    authorized=True,
                    assistant_message=last_assistant,
                ):
                    halted = halted or isinstance(ev, (RunPausedEvent, TurnEndEvent))
                    yield ev
                if halted:
                    return
            else:
                raw_answer = _interaction_answer(pending, response)
                async for ev in self._persist_tool_results(
                    thread_id, [(call, raw_answer)], opts
                ):
                    yield ev

        still_pending = await self.store.list_pending(thread_id)
        if still_pending:
            yield await self._emit(
                thread_id, RunPausedEvent(thread_id=thread_id, pending=still_pending[0])
            )
            return

        remaining = _dangling_tool_calls(await self._active(thread_id))
        if remaining:
            halted = False
            async for ev in self._run_tools(
                thread_id, remaining, opts, ctx, assistant_message=last_assistant
            ):
                halted = halted or isinstance(ev, (RunPausedEvent, TurnEndEvent))
                yield ev
            if halted:
                return

        if (
            pending.stage == "authorize"
            and not response.approved
            and last_assistant is not None
            and len(last_assistant.tool_calls) == 1
        ):
            yield await self._emit(thread_id, _turn_complete(thread_id, last_assistant))
            return

        async for ev in self._run_loop(thread_id, opts, ctx):
            yield ev

    async def _collect_result(
        self,
        thread_id: str,
        stream: AsyncIterator[RuntimeEvent],
        ctx: RunContext,
    ) -> RunResult:
        events: list[RuntimeEvent] = []
        ended: TurnEndEvent | None = None
        paused: PendingInteraction | None = None
        async for ev in stream:
            events.append(ev)
            if isinstance(ev, TurnEndEvent):
                ended = ev
            elif isinstance(ev, RunPausedEvent):
                paused = ev.pending
        return RunResult(
            thread_id=thread_id,
            assistant_message=ended.assistant_message if ended else None,
            paused=paused,
            drained=ctx.drain_token is not None and ctx.drain_token.is_draining,
            usage=ended.usage if ended else None,
            events=tuple(events),
        )

    async def run_to_completion(
        self,
        thread_id: str,
        user_input: str | UserMessage,
        *,
        options: RunOptions | None = None,
        context: RunContext | None = None,
    ) -> RunResult:
        ctx = context or RunContext(thread_id=thread_id)
        return await self._collect_result(
            thread_id,
            self.run(thread_id, user_input, options=options, context=ctx),
            ctx,
        )

    async def resume_to_completion(
        self,
        thread_id: str,
        interaction_id: str,
        response: InteractionResponse,
        *,
        options: RunOptions | None = None,
        context: RunContext | None = None,
    ) -> RunResult:
        ctx = context or RunContext(thread_id=thread_id)
        return await self._collect_result(
            thread_id,
            self.resume(
                thread_id, interaction_id, response, options=options, context=ctx
            ),
            ctx,
        )

    async def compact(
        self,
        thread_id: str,
        *,
        options: RunOptions | None = None,
        context: RunContext | None = None,
    ) -> CompactedEvent | None:
        """Offline manual compaction entry point (bypasses token threshold)."""
        if context is None:
            session = await self.store.get_session(thread_id)
            ctx = RunContext(
                thread_id=thread_id,
                workspace=session.workspace if session is not None else "",
            )
        else:
            ctx = context
        compacted: CompactedEvent | None = None
        async for ev in self._compact(
            thread_id, options or self.default_options, ctx, force=True
        ):
            if isinstance(ev, CompactedEvent):
                compacted = ev
        return compacted

    # ── Shared helpers ──

    async def _emit(self, thread_id: str, event: RuntimeEvent) -> RuntimeEvent:
        await self.observer.on_event(thread_id, event)
        return event

    async def _tools(self, opts: RunOptions) -> list[Tool]:
        return await self.tools.get_tools(
            enabled=opts.enabled_tools, disabled=opts.disabled_tools
        )

    async def _active(self, thread_id: str) -> list[Message]:
        return active_messages(await self.store.load_active(thread_id))

    def _hook_ctx(
        self,
        event: HookEvent,
        thread_id: str,
        messages: Sequence[Message],
        ctx: RunContext,
        payload: dict[str, Any] | None = None,
    ) -> HookContext:
        return HookContext(
            event=event,
            thread_id=thread_id,
            messages=tuple(messages),
            payload=payload or {},
            state=ctx.state,
        )

    def _build_request(
        self, messages: Sequence[Message], tools: Sequence[Tool], opts: RunOptions
    ) -> ModelRequest:
        return ModelRequest(
            messages=tuple(messages),
            system_prompt=opts.system_prompt,
            tools=tuple(t.to_spec() for t in tools),
            builtin_tools=opts.builtin_tools,
            max_tokens=opts.max_tokens,
            temperature=opts.temperature,
            reasoning_effort=opts.reasoning_effort,
            cache_control=opts.cache_control,
            extra_body=opts.extra_body,
            extra_headers=opts.extra_headers,
            provider_options=opts.provider_options,
        )

    async def _recover_stale_state(self, thread_id: str) -> None:
        dangling = _dangling_tool_calls(await self._active(thread_id))
        if not dangling:
            return
        await self.store.clear_pending(thread_id)
        await self.store.append_messages(
            thread_id,
            [
                ToolResultMessage.from_content(
                    tc.id,
                    tc.name,
                    "Previous run ended before this tool call completed.",
                    is_error=True,
                    meta={SYNTHETIC: True},
                )
                for tc in dangling
            ],
        )

    # ── Compaction ──

    async def _compact(
        self,
        thread_id: str,
        opts: RunOptions,
        ctx: RunContext,
        *,
        force: bool,
        pending: Sequence[Message] = (),
    ) -> AsyncIterator[RuntimeEvent]:
        if self.compactor is None:
            return
        active = await self.store.load_active(thread_id)
        if not active.tail or not self.compactor.should_compact(
            active, model=self.model, pending=pending, force=force
        ):
            return
        yield await self._emit(
            thread_id, CompactStartEvent(thread_id=thread_id, force=force)
        )
        base_request = self._build_request((), await self._tools(opts), opts)
        record = None
        for attempt in range(opts.stream_retries + 1):
            try:
                record = await self.compactor.compact(
                    active, model=self.model, base_request=base_request, force=force
                )
                break
            except TransientModelError as exc:
                await self.observer.on_error(thread_id, exc)
                if attempt < opts.stream_retries:
                    delay = opts.stream_retry_delay * (attempt + 1)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                yield await self._emit(
                    thread_id, CompactEndEvent(thread_id=thread_id, ok=False)
                )
                return
            except Exception as exc:
                await self.observer.on_error(thread_id, exc)
                yield await self._emit(
                    thread_id, CompactEndEvent(thread_id=thread_id, ok=False)
                )
                return
        if record is not None:
            if self.context_injector is not None and isinstance(
                record.message, UserMessage
            ):
                injected_carrier = await self.context_injector.inject(
                    record.message,
                    (),
                    self._hook_ctx(
                        "UserPromptSubmit",
                        thread_id,
                        (),
                        ctx,
                        {"workspace": ctx.workspace},
                    ),
                )
                record = replace(record, message=injected_carrier)
            await self.store.save_compaction(thread_id, record)
            yield await self._emit(
                thread_id,
                CompactedEvent(
                    up_to_seq=record.up_to_seq, message_id=record.message.id
                ),
            )
        yield await self._emit(
            thread_id,
            CompactEndEvent(thread_id=thread_id, ok=True, compacted=record is not None),
        )

    # ── Main loop ──

    async def _run_loop(
        self,
        thread_id: str,
        opts: RunOptions,
        ctx: RunContext,
        *,
        skip_initial_compact: bool = False,
    ) -> AsyncIterator[RuntimeEvent]:
        output_retries = 0
        stream_retries = 0
        malformed_retried = False
        ptl_retried = False
        stop_hook_active = False
        last: AssistantMessage | None = None

        for _ in range(opts.max_iterations):
            if ctx.drain_token is not None and ctx.drain_token.is_draining:
                yield await self._emit(thread_id, _turn_complete(thread_id, last))
                return

            if (
                not skip_initial_compact
                and output_retries == 0
                and stream_retries == 0
                and not malformed_retried
                and not ptl_retried
            ):
                async for ev in self._compact(thread_id, opts, ctx, force=False):
                    yield ev

            tools = await self._tools(opts)
            messages = await self._active(thread_id)
            if output_retries:
                messages.append(
                    UserMessage.synthetic(wrap_tag(REMINDER_TAG, opts.retry_prompt))
                )
            request = self._build_request(messages, tools, opts)

            await self.observer.on_model_start(thread_id, request)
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
                    yield await self._emit(thread_id, ev)
            except PromptTooLongError as err:
                await self.observer.on_error(thread_id, err)
                if not ptl_retried:
                    compacted = False
                    async for ev in self._compact(thread_id, opts, ctx, force=True):
                        compacted = compacted or isinstance(ev, CompactedEvent)
                        yield ev
                    if compacted:
                        ptl_retried = True
                        continue
                yield await self._emit(
                    thread_id, ErrorEvent(message=str(err), code="prompt_too_long")
                )
                raise
            except TransientModelError as err:
                await self.observer.on_error(thread_id, err)
                if stream_retries < opts.stream_retries:
                    stream_retries += 1
                    delay = opts.stream_retry_delay * stream_retries
                    yield await self._emit(
                        thread_id,
                        TurnRollbackEvent(
                            reason="transient_error",
                            attempt=stream_retries,
                            delay=delay,
                        ),
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                yield await self._emit(
                    thread_id,
                    ErrorEvent(message=str(err), code=err.code or type(err).__name__),
                )
                raise
            except asyncio.CancelledError:
                partial = _interrupted_reply(text, thinking, self.model.origin)
                if partial is not None:
                    await self.store.append_messages(thread_id, [partial])
                raise
            except Exception as exc:
                await self.observer.on_error(thread_id, exc)
                yield await self._emit(
                    thread_id, ErrorEvent(message=str(exc), code=type(exc).__name__)
                )
                raise

            if completed is None:
                raise ModelError("Model stream ended without a ModelCompletedEvent")
            ptl_retried = False
            stream_retries = 0
            await self.observer.on_model_end(thread_id, completed)

            if completed.finish_reason == "length":
                if output_retries < opts.output_retries:
                    output_retries += 1
                    yield await self._emit(
                        thread_id, TurnRollbackEvent(reason="output_truncated")
                    )
                    continue
                yield await self._emit(
                    thread_id, TurnRollbackEvent(reason="output_retry_exhausted")
                )
                yield await self._emit(
                    thread_id, _turn_complete(thread_id, None, completed.usage)
                )
                return
            output_retries = 0

            if any(_is_malformed_call(tc) for tc in completed.tool_calls):
                if not malformed_retried:
                    malformed_retried = True
                    yield await self._emit(
                        thread_id, TurnRollbackEvent(reason="malformed_tool_call")
                    )
                    continue
                completed = replace(
                    completed,
                    tool_calls=tuple(
                        tc for tc in completed.tool_calls if not _is_malformed_call(tc)
                    ),
                )

            malformed_retried = False
            skip_initial_compact = False
            last = completed
            await self.store.append_messages(thread_id, [completed])

            if not completed.tool_calls:
                interjections = ctx.inbox.drain() if ctx.inbox is not None else []
                if interjections:
                    await self.store.append_messages(thread_id, interjections)
                    yield await self._emit(
                        thread_id,
                        InterjectionEvent(
                            thread_id=thread_id, messages=tuple(interjections)
                        ),
                    )
                    continue
                stop = await self.hooks.dispatch_first(
                    self._hook_ctx(
                        "Stop",
                        thread_id,
                        await self._active(thread_id),
                        ctx,
                        {"stop_hook_active": stop_hook_active},
                    )
                )
                if isinstance(stop, HookBlock):
                    stop_hook_active = True
                    reason = stop.reason.strip() or "Stop blocked by hook. Continue."
                    await self.store.append_messages(
                        thread_id,
                        [UserMessage.synthetic(wrap_tag(REMINDER_TAG, reason))],
                    )
                    continue
                reminders = _reminders([stop])
                if reminders:
                    stop_hook_active = True
                    await self.store.append_messages(thread_id, reminders)
                    continue
                yield await self._emit(thread_id, _turn_complete(thread_id, completed))
                return

            halted = False
            async for ev in self._run_tools(
                thread_id,
                completed.tool_calls,
                opts,
                ctx,
                assistant_message=completed,
            ):
                halted = halted or isinstance(ev, (RunPausedEvent, TurnEndEvent))
                yield ev
            if halted:
                return

            post = await self.hooks.dispatch_collect(
                self._hook_ctx(
                    "PostToolUse",
                    thread_id,
                    await self._active(thread_id),
                    ctx,
                    {
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in completed.tool_calls
                        ]
                    },
                )
            )
            interjections = ctx.inbox.drain() if ctx.inbox is not None else []
            follow_ups = [*_reminders(post), *interjections]
            if follow_ups:
                await self.store.append_messages(thread_id, follow_ups)
            if interjections:
                yield await self._emit(
                    thread_id,
                    InterjectionEvent(
                        thread_id=thread_id, messages=tuple(interjections)
                    ),
                )

        yield await self._emit(
            thread_id,
            ErrorEvent(
                message=f"Reached max_iterations ({opts.max_iterations})",
                code="max_iterations",
            ),
        )
        yield await self._emit(thread_id, _turn_complete(thread_id, last))

    # ── Tool execution ──

    async def _persist_tool_results(
        self,
        thread_id: str,
        completed: Sequence[tuple[ToolCall, ToolResult]],
        opts: RunOptions,
    ) -> AsyncIterator[RuntimeEvent]:
        if not completed:
            return
        if len(completed) == 1:
            call, res = completed[0]
            truncated = [
                await truncate_tool_result(
                    res,
                    max_bytes=opts.tool_max_bytes,
                    sink=opts.overflow_sink,
                    tool_name=call.name,
                    tool_call_id=call.id,
                )
            ]
        else:
            truncated = await truncate_tool_batch(
                [(call.name, call.id, res) for call, res in completed],
                tool_max_bytes=opts.tool_max_bytes,
                round_max_bytes=opts.round_max_bytes,
                sink=opts.overflow_sink,
            )
        results = [
            _result_message(call, res)
            for (call, _), res in zip(completed, truncated, strict=True)
        ]
        await self.store.append_messages(thread_id, results)
        for (call, _), msg in zip(completed, results, strict=True):
            await self.observer.on_tool_end(thread_id, call, msg)
            yield await self._emit(
                thread_id,
                ToolCallEndEvent(tool_call_id=call.id, tool_name=call.name, result=msg),
            )

    async def _run_tools(
        self,
        thread_id: str,
        calls: Sequence[ToolCall],
        opts: RunOptions,
        ctx: RunContext,
        *,
        authorized: bool = False,
        assistant_message: AssistantMessage | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        """Execute a batch concurrently, persist results in call order, and emit
        RunPausedEvent for suspension or TurnEndEvent when user interaction halts the turn."""
        tool_map = {t.name: t for t in await self._tools(opts)}
        history = tuple(await self._active(thread_id))
        queue: asyncio.Queue[RuntimeEvent | None] = asyncio.Queue()

        async def invoke_call(call: ToolCall) -> CallOutcome:
            await queue.put(
                ToolCallStartEvent(
                    tool_call_id=call.id, tool_name=call.name, arguments=call.arguments
                )
            )
            return await self._invoke(thread_id, call, tool_map, ctx, queue.put)

        async def run_one(call: ToolCall) -> CallOutcome:
            if not authorized:
                gate = await self._authorize(thread_id, call, history, ctx, queue.put)
                if gate is not None:
                    return gate
            return await invoke_call(call)

        async def run_batched() -> list[CallOutcome]:
            gates = await asyncio.gather(
                *(self._check_gate(thread_id, c, history, ctx) for c in calls)
            )
            results: list[CallOutcome | None] = [None] * len(calls)
            approval_batch: list[tuple[int, ToolCall, InteractionRequest]] = []
            tasks: list[Awaitable[None]] = []

            async def _run_allowed(idx: int, call: ToolCall) -> None:
                results[idx] = await invoke_call(call)

            async def _run_other_ask(
                idx: int, call: ToolCall, req: InteractionRequest
            ) -> None:
                assert self.interaction is not None
                reply = await self._interact(
                    self.interaction,
                    thread_id,
                    PendingInteraction(
                        request=req, tool_call_id=call.id, stage="authorize"
                    ),
                    queue.put,
                )
                if isinstance(reply, PauseSignal):
                    results[idx] = reply
                elif reply.approved:
                    results[idx] = await invoke_call(call)
                else:
                    results[idx] = _CallResult(
                        ToolResult.error(
                            str(
                                reply.data.get("reason")
                                or f"Tool '{call.name}' rejected ({reply.decision})."
                            )
                        ),
                        stop=reply.stop,
                        rejected_by_user=True,
                    )

            for idx, (call, (status, detail)) in enumerate(
                zip(calls, gates, strict=True)
            ):
                if status == "done":
                    results[idx] = detail
                elif status == "allow":
                    tasks.append(_run_allowed(idx, call))
                elif status == "ask":
                    assert isinstance(detail, InteractionRequest)
                    if detail.kind == "tool_approval":
                        approval_batch.append((idx, call, detail))
                    else:
                        tasks.append(_run_other_ask(idx, call, detail))

            async def _run_approval_batch() -> None:
                assert self.interaction is not None
                if len(approval_batch) == 1:
                    first_call, req = approval_batch[0][1], approval_batch[0][2]
                else:
                    first_call = approval_batch[0][1]
                    merged: list[dict[str, Any]] = []
                    for _, call, single_req in approval_batch:
                        items = single_req.payload.get("tool_calls")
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
                    self.interaction,
                    thread_id,
                    PendingInteraction(
                        request=req, tool_call_id=first_call.id, stage="authorize"
                    ),
                    queue.put,
                )
                if isinstance(reply, PauseSignal):
                    for idx, _, _ in approval_batch:
                        results[idx] = reply
                    return
                decisions = reply.data.get("decisions")
                approved_tasks: list[Awaitable[None]] = []
                for pos, (idx, call, _) in enumerate(approval_batch):
                    dec = (
                        str(decisions[pos])
                        if isinstance(decisions, list) and pos < len(decisions)
                        else reply.decision
                    )
                    if dec in ("approve", "allow"):
                        approved_tasks.append(_run_allowed(idx, call))
                    else:
                        results[idx] = _CallResult(
                            ToolResult.error(
                                str(
                                    reply.data.get("reason")
                                    or f"Tool '{call.name}' rejected ({dec})."
                                )
                            ),
                            stop=reply.stop,
                            rejected_by_user=True,
                        )
                if approved_tasks:
                    await asyncio.gather(*approved_tasks)

            if approval_batch:
                tasks.append(_run_approval_batch())
            if tasks:
                await asyncio.gather(*tasks)
            return [r for r in results if r is not None]

        async def run_all() -> list[CallOutcome]:
            try:
                if (
                    not authorized
                    and opts.batch_tool_approvals
                    and self.interaction is not None
                ):
                    return await run_batched()
                return await asyncio.gather(*(run_one(c) for c in calls))
            finally:
                await queue.put(None)

        task = asyncio.create_task(run_all())
        try:
            while (ev := await queue.get()) is not None:
                yield await self._emit(thread_id, ev)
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
            thread_id, [(call, out.result) for call, out in completed], opts
        ):
            yield ev

        pause = next((out for out in outcomes if isinstance(out, PauseSignal)), None)
        if pause is not None:
            yield await self._emit(
                thread_id, RunPausedEvent(thread_id=thread_id, pending=pause.pending)
            )
            return

        call_results = [out for _, out in completed]
        stopped = any(out.stop for out in call_results) or (
            not any(out.executed for out in call_results)
            and any(out.rejected_by_user for out in call_results)
        )
        if stopped:
            yield await self._emit(
                thread_id, _turn_complete(thread_id, assistant_message)
            )

    def _tool_ctx(
        self,
        thread_id: str,
        call: ToolCall,
        ctx: RunContext,
        request_interaction: Callable[
            [InteractionRequest], Awaitable[InteractionResponse | PauseSignal]
        ]
        | None = None,
    ) -> ToolContext:
        return ToolContext(
            thread_id=thread_id,
            tool_call_id=call.id,
            tool_args=dict(ctx.tool_args),
            state=ctx.state,
            request_interaction=request_interaction,
        )

    async def _interact(
        self,
        channel: InteractionChannel,
        thread_id: str,
        pending: PendingInteraction,
        emit: Emit,
    ) -> InteractionResponse | PauseSignal:
        await emit(InteractionRequestedEvent(pending=pending))
        reply = await channel.request(thread_id, pending)
        if isinstance(reply, InteractionResponse):
            await emit(
                InteractionResolvedEvent(
                    interaction_id=reply.interaction_id, decision=reply.decision
                )
            )
        return reply

    async def _check_gate(
        self,
        thread_id: str,
        call: ToolCall,
        history: Sequence[Message],
        ctx: RunContext,
    ) -> tuple[str, Any]:
        """Evaluate PreToolUse hook + authorizer without interacting yet."""
        hook = await self.hooks.dispatch_first(
            self._hook_ctx(
                "PreToolUse",
                thread_id,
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
            return (
                "done",
                _CallResult(
                    ToolResult.error(
                        hook.reason or f"Tool '{call.name}' blocked by hook."
                    )
                ),
            )

        decision = await self.authorizer.authorize(
            call, self._tool_ctx(thread_id, call, ctx)
        )
        match decision:
            case Allow():
                return ("allow", None)
            case Deny():
                return (
                    "done",
                    _CallResult(
                        ToolResult.error(
                            decision.reason or f"Tool '{call.name}' denied."
                        )
                    ),
                )
            case Ask():
                if self.interaction is None:
                    return (
                        "done",
                        _CallResult(
                            ToolResult.error(
                                "Tool requires approval but no InteractionChannel is configured."
                            )
                        ),
                    )
                return ("ask", decision.request)
            case _:
                assert_never(decision)

    async def _authorize(
        self,
        thread_id: str,
        call: ToolCall,
        history: Sequence[Message],
        ctx: RunContext,
        emit: Emit,
    ) -> CallOutcome | None:
        """Return None when the call may run, otherwise its final outcome."""
        status, detail = await self._check_gate(thread_id, call, history, ctx)
        if status == "allow":
            return None
        if status == "done":
            return detail
        assert self.interaction is not None
        reply = await self._interact(
            self.interaction,
            thread_id,
            PendingInteraction(
                request=detail,
                tool_call_id=call.id,
                stage="authorize",
            ),
            emit,
        )
        if isinstance(reply, PauseSignal):
            return reply
        if reply.approved:
            return None
        return _CallResult(
            ToolResult.error(
                str(
                    reply.data.get("reason")
                    or f"Tool '{call.name}' rejected ({reply.decision})."
                )
            ),
            stop=reply.stop,
            rejected_by_user=True,
        )

    async def _invoke(
        self,
        thread_id: str,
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
                thread_id,
                PendingInteraction(request=req, tool_call_id=call.id, stage="tool"),
                emit,
            )
            if isinstance(reply, PauseSignal):
                pauses.append(reply)
            elif reply.stop:
                stopped = True
            return reply

        await self.observer.on_tool_start(thread_id, call)
        result = await tool.execute(
            call.arguments,
            self._tool_ctx(
                thread_id,
                call,
                ctx,
                request_interaction if channel is not None else None,
            ),
        )
        return pauses[0] if pauses else _CallResult(result, executed=True, stop=stopped)
