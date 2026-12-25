from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from chrysa.hooks.inject import apply_hook_additions, build_hook_reminders
from chrysa.hooks.schema import HookBlock, HookContext, HookEvent
from chrysa.llm.base import (
    ModelCompletedEvent,
    ModelError,
    ModelRequest,
    PromptTooLongError,
    RateLimitError,
    TransientModelError,
)
from chrysa.runner._tools import (
    ToolBatchExecution,
    ToolOutcome,
    rejected_outcome,
    resolve_batch_decision,
    should_stop_after_tools,
    to_result_message,
)
from chrysa.runner.config import RunContext, RunnerConfig
from chrysa.stores.base import CompactionRecord, ModelContext
from chrysa.tools.base import Tool, ToolResult
from chrysa.tools.offload import OffloadContext
from chrysa.types import (
    APPROVE_DECISIONS,
    REMINDER_TAG,
    AssistantMessage,
    CompactedEvent,
    CompactEndEvent,
    CompactStartEvent,
    ContentBlock,
    ErrorEvent,
    InteractionResolvedEvent,
    InteractionResponse,
    InterjectionEvent,
    Message,
    OutputTruncatedEvent,
    PauseSignal,
    PendingInteraction,
    RollbackReason,
    RunPausedEvent,
    RuntimeEvent,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ToolCall,
    ToolCallEndEvent,
    ToolResultMessage,
    TurnEndEvent,
    TurnRollbackEvent,
    TurnStartEvent,
    Usage,
    UserMessage,
    wrap_tag,
)

if TYPE_CHECKING:
    from chrysa.runner.engine import AgentRunner

TurnStatus: TypeAlias = Literal["running", "stopped", "completed"]


@dataclass
class SessionTurn:
    """Per-invocation session turn execution bound under ``store.acquire_session``."""

    runner: AgentRunner
    session_id: str
    workspace: str
    ctx: RunContext
    total_usage: Usage | None = None
    status: TurnStatus = "running"
    compact_suppressed: bool = False

    @property
    def is_running(self) -> bool:
        return self.status == "running"

    async def run(
        self, user_input: str | UserMessage | Sequence[UserMessage] | None
    ) -> AsyncIterator[RuntimeEvent]:
        if user_input is None:
            yield await self.emit(
                TurnStartEvent(session_id=self.session_id, user_message_id="")
            )
            async for event in self.run_loop():
                yield event
            return

        leading, user_msg = _normalize_user_input(user_input)
        history = await self._load_messages()
        results = await self.runner.hooks.dispatch_collect(
            self.hook_ctx("UserPromptSubmit", (*history, *leading, user_msg))
        )
        if (
            block := next((r for r in results if isinstance(r, HookBlock)), None)
        ) is not None:
            yield await self.emit(
                ErrorEvent(
                    message=block.reason or "Blocked by hook", code="hook_blocked"
                )
            )
            yield await self.emit(self.turn_end(None))
            return

        candidate_msg = apply_hook_additions(user_msg, results, (*history, *leading))
        compacted = False
        async for event in self.compact(force=False, pending=(*leading, candidate_msg)):
            compacted = compacted or isinstance(event, CompactedEvent)
            yield event

        final_msg = (
            apply_hook_additions(
                user_msg, results, (*(await self._load_messages()), *leading)
            )
            if compacted
            else candidate_msg
        )
        persisted = (*leading, final_msg)
        await self._append(
            persisted, workspace=persist_workspace(self.ctx, self.workspace)
        )
        yield await self.emit(
            TurnStartEvent(
                session_id=self.session_id,
                user_message_id=final_msg.id,
                messages=persisted,
            )
        )
        async for event in self.run_loop(skip_initial_compact=True):
            yield event

    async def resume(
        self, interaction_id: str, response: InteractionResponse
    ) -> AsyncIterator[RuntimeEvent]:
        store = self.runner.store
        pending = await store.get_pending(self.session_id, interaction_id)
        if pending is None:
            raise ValueError(
                f"No pending interaction {interaction_id!r} for session {self.session_id!r}"
            )
        await store.clear_pending(self.session_id, interaction_id)
        yield await self.emit(
            InteractionResolvedEvent(
                interaction_id=interaction_id, decision=response.decision
            )
        )

        messages = await self._load_messages()
        dangling = dangling_tool_calls(messages)
        last_assistant = _last_assistant_message(messages)

        if response.stop:
            await store.clear_pending(self.session_id)
            async for ev in self.persist_tool_results(
                _stopped_call_results(pending, response, dangling)
            ):
                yield ev
            yield await self.emit(self.turn_end(last_assistant))
            return

        if pending.stage == "authorize":
            targets, rejected = _authorized_targets(pending, response, dangling)
            if targets:
                allow_stop = last_assistant is not None and len(targets) == len(
                    last_assistant.tool_calls
                )
                async for ev in self.run_tools(
                    targets,
                    authorized=True,
                    pre_outcomes=rejected,
                    assistant_message=last_assistant,
                    allow_stop=allow_stop,
                ):
                    yield ev
                if not self.is_running:
                    return
        elif (
            call := next((c for c in dangling if c.id == pending.tool_call_id), None)
        ) is not None:
            async for ev in self.persist_tool_results(
                [(call, _tool_interaction_result(response))]
            ):
                yield ev

        if still_pending := await store.list_pending(self.session_id):
            yield await self.emit(
                RunPausedEvent(session_id=self.session_id, pending=still_pending[0])
            )
            return

        if remaining := dangling_tool_calls(await self._load_messages()):
            async for ev in self.run_tools(remaining, assistant_message=last_assistant):
                yield ev
            if not self.is_running:
                return

        async for ev in self.run_loop():
            yield ev

    async def run_loop(
        self, *, skip_initial_compact: bool = False
    ) -> AsyncIterator[RuntimeEvent]:
        state = _LoopState(compact_due=not skip_initial_compact)
        cfg = self.runner.config

        for _ in range(cfg.max_iterations):
            if self.ctx.drain_token is not None and self.ctx.drain_token.is_draining:
                yield await self.emit(self.turn_end(state.last_assistant))
                return

            if state.compact_due:
                state.compact_due = False
                async for event in self.compact(force=False):
                    yield event

            request = await self._prepare_step_request(state)
            completed: AssistantMessage | None = None
            async for event in self._stream_step(request, state):
                if isinstance(event, ModelCompletedEvent):
                    completed = event.message
                else:
                    yield event
            if completed is None:
                continue

            if completed.finish_reason == "length":
                async for event in self._handle_length_truncation(
                    request, completed, state
                ):
                    yield event
                if not self.is_running:
                    return
                continue

            state.tool_truncation_reminder = None
            state.continuations = 0

            if any(_is_malformed_call(call) for call in completed.tool_calls):
                if not state.malformed_retried:
                    state.malformed_retried = True
                    yield await self.emit(
                        TurnRollbackEvent(reason="malformed_tool_call")
                    )
                    continue
                completed = _strip_malformed_calls(completed)

            state.malformed_retried = False
            state.last_assistant = completed
            await self._append([completed])
            state.compact_due = True

            if not completed.tool_calls:
                async for event in self._handle_no_tool_calls(completed, state):
                    yield event
                if not self.is_running:
                    return
                continue

            async for event in self.run_tools(
                completed.tool_calls, assistant_message=completed
            ):
                yield event
            if not self.is_running:
                return

            async for event in self._after_tool_calls(completed.tool_calls):
                yield event

        yield await self.emit(
            ErrorEvent(
                message=f"Reached max_iterations ({cfg.max_iterations})",
                code="max_iterations",
            )
        )
        yield await self.emit(self.turn_end(state.last_assistant))

    async def compact(
        self,
        *,
        force: bool,
        keep_recent: bool = True,
        pending: Sequence[Message] = (),
    ) -> AsyncIterator[RuntimeEvent]:
        if (
            model_context := await self._check_compact(force=force, pending=pending)
        ) is None:
            return

        yield await self.emit(
            CompactStartEvent(session_id=self.session_id, force=force)
        )
        cooldowns = self.runner._compact_cooldowns
        ok, record = await self._run_compactor(
            model_context, force=force, keep_recent=keep_recent
        )
        if not ok:
            if not force:
                self.compact_suppressed = True
                cooldowns.record_failure(self.session_id, self.runner.config)
            yield await self.emit(CompactEndEvent(session_id=self.session_id, ok=False))
            return

        if record is not None:
            self.compact_suppressed = False
            cooldowns.record_success(self.session_id)
            archived = tuple(
                it.message for it in model_context.tail if it.seq <= record.up_to_seq
            )
            compact_results = await self.runner.hooks.dispatch_collect(
                self.hook_ctx(
                    "Compact",
                    archived,
                    {
                        "up_to_seq": record.up_to_seq,
                        "compacted_count": len(archived),
                        "kept_count": len(model_context.tail) - len(archived),
                        "force": force,
                    },
                )
            )
            record = replace(
                record,
                message=apply_hook_additions(
                    record.message,
                    compact_results,
                    model_context.messages,
                    reset_digest=True,
                ),
            )
            await self.runner.store.save_compaction(self.session_id, record)
            yield await self.emit(
                CompactedEvent(
                    up_to_seq=record.up_to_seq,
                    message_id=record.message.id,
                    usage=record.usage,
                )
            )

        yield await self.emit(
            CompactEndEvent(
                session_id=self.session_id, ok=True, compacted=record is not None
            )
        )

    async def run_tools(
        self,
        calls: Sequence[ToolCall],
        *,
        authorized: bool = False,
        pre_outcomes: Mapping[str, ToolOutcome] | None = None,
        assistant_message: AssistantMessage | None = None,
        allow_stop: bool = True,
    ) -> AsyncIterator[RuntimeEvent]:
        batch = ToolBatchExecution(
            turn=self,
            history=tuple(await self._load_messages()),
            tool_map={t.name: t for t in await self.runner.tools.get_tools()},
        )
        task = asyncio.create_task(
            batch.run(calls, authorized=authorized, pre_outcomes=pre_outcomes)
        )
        try:
            while (event := await batch.queue.get()) is not None:
                yield await self.emit(event)
            outcomes = await task
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

        completed = [
            (call, out)
            for call, out in zip(calls, outcomes, strict=True)
            if isinstance(out, ToolOutcome)
        ]
        async for event in self.persist_tool_results(
            [(call, out.result) for call, out in completed]
        ):
            yield event

        if (
            pause := next(
                (out for out in outcomes if isinstance(out, PauseSignal)), None
            )
        ) is not None:
            yield await self.emit(
                RunPausedEvent(session_id=self.session_id, pending=pause.pending)
            )
            return

        if allow_stop and should_stop_after_tools([out for _, out in completed]):
            yield await self.emit(self.turn_end(assistant_message))

    async def persist_tool_results(
        self, completed: Sequence[tuple[ToolCall, ToolResult]]
    ) -> AsyncIterator[RuntimeEvent]:
        if not completed:
            return
        offloader = self.runner.offloader
        processed = (
            [result for _, result in completed]
            if offloader is None
            else await offloader.offload_batch(
                [(self._offload_ctx(call), result) for call, result in completed]
            )
        )
        results = [
            to_result_message(call, result)
            for (call, _), result in zip(completed, processed, strict=True)
        ]
        await self._append(results)
        for (call, _), msg in zip(completed, results, strict=True):
            await self.runner.observer.on_tool_end(self.session_id, call, msg)
            yield await self.emit(
                ToolCallEndEvent(tool_call_id=call.id, tool_name=call.name, result=msg)
            )

    async def emit(self, event: RuntimeEvent) -> RuntimeEvent:
        if isinstance(event, CompactedEvent):
            self.total_usage = add_usage(self.total_usage, event.usage)
        elif isinstance(event, (RunPausedEvent, TurnEndEvent)) and self.is_running:
            self.status = "stopped"
        await self.runner.observer.on_event(self.session_id, event)
        return event

    def hook_ctx(
        self,
        event: HookEvent,
        messages: Sequence[Message] = (),
        payload: dict[str, Any] | None = None,
    ) -> HookContext:
        return HookContext(
            event=event,
            session_id=self.session_id,
            workspace=self.workspace,
            messages=tuple(messages),
            payload=dict(payload or {}),
            state=self.ctx.state,
        )

    def build_request(
        self, messages: Sequence[Message], tools: Sequence[Tool]
    ) -> ModelRequest:
        return self.runner.model.resolve_request(
            ModelRequest(
                messages=tuple(messages),
                system_prompt=self.runner.system_prompt,
                tools=tuple(t.to_spec() for t in tools),
            )
        )

    def turn_end(self, message: AssistantMessage | None) -> TurnEndEvent:
        return TurnEndEvent(
            session_id=self.session_id,
            assistant_message=message,
            usage=self.total_usage,
        )

    async def _prepare_step_request(self, state: _LoopState) -> ModelRequest:
        tools = await self.runner.tools.get_tools()
        messages = await self._load_messages()
        if state.tool_truncation_reminder is not None:
            messages.append(
                UserMessage.synthetic(
                    wrap_tag(REMINDER_TAG, state.tool_truncation_reminder)
                )
            )
        return self.build_request(messages, tools)

    async def _stream_step(
        self, request: ModelRequest, state: _LoopState
    ) -> AsyncIterator[RuntimeEvent | ModelCompletedEvent]:
        observer = self.runner.observer
        model = self.runner.model
        await observer.on_model_start(self.session_id, request)
        text: list[str] = []
        thinking: list[str] = []
        completed: AssistantMessage | None = None

        try:
            async for event in model.stream(request):
                if isinstance(event, ModelCompletedEvent):
                    completed = event.message
                    continue
                if isinstance(event, TextDeltaEvent):
                    text.append(event.delta)
                elif isinstance(event, ThinkingDeltaEvent):
                    thinking.append(event.delta)
                yield await self.emit(event)
        except PromptTooLongError as exc:
            await observer.on_error(self.session_id, exc)
            if not state.overflow_retried:
                compacted = False
                async for event in self.compact(force=True):
                    compacted = compacted or isinstance(event, CompactedEvent)
                    yield event
                if compacted:
                    state.overflow_retried = True
                    return
            yield await self.emit(ErrorEvent(message=str(exc), code="prompt_too_long"))
            raise
        except TransientModelError as exc:
            await observer.on_error(self.session_id, exc)
            cfg = self.runner.config
            if (
                state.retries < cfg.max_retries
                and (delay := _compute_retry_delay(exc, cfg, state.retries + 1))
                is not None
            ):
                state.retries += 1
                reason: RollbackReason = (
                    "rate_limit"
                    if isinstance(exc, RateLimitError)
                    else "transient_error"
                )
                yield await self.emit(
                    TurnRollbackEvent(reason=reason, attempt=state.retries, delay=delay)
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                return
            yield await self.emit(
                ErrorEvent(message=str(exc), code=exc.code or type(exc).__name__)
            )
            raise
        except asyncio.CancelledError:
            if (
                partial := _interrupted_reply(text, thinking, model.origin)
            ) is not None:
                await self._append([partial])
            raise
        except Exception as exc:
            await observer.on_error(self.session_id, exc)
            yield await self.emit(ErrorEvent(message=str(exc), code=type(exc).__name__))
            raise

        if completed is None:
            raise ModelError("Model stream ended without a ModelCompletedEvent")
        state.overflow_retried = False
        state.retries = 0
        self.total_usage = add_usage(self.total_usage, completed.usage)
        await observer.on_model_end(self.session_id, completed)
        yield ModelCompletedEvent(message=completed)

    async def _handle_length_truncation(
        self,
        request: ModelRequest,
        completed: AssistantMessage,
        state: _LoopState,
    ) -> AsyncIterator[RuntimeEvent]:
        cfg = self.runner.config
        limit = _output_limit(request, completed)
        if completed.tool_calls:
            if state.tool_truncation_reminder is None:
                state.tool_truncation_reminder = _render_limit_prompt(
                    cfg.tool_truncation_prompt, limit
                )
                yield await self.emit(
                    TurnRollbackEvent(reason="tool_call_truncated", attempt=1)
                )
                return
            yield await self.emit(
                TurnRollbackEvent(reason="tool_call_truncated", attempt=2)
            )
            yield await self.emit(
                ErrorEvent(
                    message="Tool call exceeded output token limit after retry",
                    code="tool_call_truncated",
                )
            )
            yield await self.emit(self.turn_end(state.last_assistant))
            return

        state.tool_truncation_reminder = None
        state.last_assistant = completed
        if state.continuations >= cfg.max_continuations:
            await self._append([completed])
            yield await self.emit(
                OutputTruncatedEvent(message=completed, max_tokens=limit)
            )
            self.status = "completed"
            yield await self.emit(self.turn_end(completed))
            return

        state.continuations += 1
        continue_msg = UserMessage.synthetic(
            wrap_tag(REMINDER_TAG, _render_limit_prompt(cfg.continue_prompt, limit))
        )
        await self._append([completed, continue_msg])
        yield await self.emit(OutputTruncatedEvent(message=completed, max_tokens=limit))

    async def _handle_no_tool_calls(
        self, completed: AssistantMessage, state: _LoopState
    ) -> AsyncIterator[RuntimeEvent]:
        if (interjection := await self._flush_interjections()) is not None:
            yield interjection
            return

        history = await self._load_messages()
        stop_result = await self.runner.hooks.dispatch_first(
            self.hook_ctx("Stop", history, {"stop_hook_active": state.stop_hook_active})
        )
        if isinstance(stop_result, HookBlock):
            state.stop_hook_active = True
            reason = stop_result.reason.strip() or "Stop blocked by hook. Continue."
            await self._append([UserMessage.synthetic(wrap_tag(REMINDER_TAG, reason))])
            return

        if reminders := build_hook_reminders([stop_result], history):
            state.stop_hook_active = True
            await self._append(reminders)
            return

        if (interjection := await self._flush_interjections()) is not None:
            yield interjection
            return

        self.status = "completed"
        yield await self.emit(self.turn_end(completed))

    async def _after_tool_calls(
        self, tool_calls: Sequence[ToolCall]
    ) -> AsyncIterator[RuntimeEvent]:
        history = await self._load_messages()
        post_results = await self.runner.hooks.dispatch_collect(
            self.hook_ctx(
                "PostToolUse",
                history,
                {
                    "tool_calls": [
                        {"id": call.id, "name": call.name, "arguments": call.arguments}
                        for call in tool_calls
                    ]
                },
            )
        )
        interjection = self._drain_interjections()
        follow_ups = [
            *build_hook_reminders(post_results, history),
            *(interjection.messages if interjection is not None else ()),
        ]
        if follow_ups:
            await self._append(follow_ups)
        if interjection is not None:
            yield await self.emit(interjection)

    async def _check_compact(
        self, *, force: bool, pending: Sequence[Message]
    ) -> ModelContext | None:
        compactor = self.runner.compactor
        if compactor is None:
            return None
        cooldowns = self.runner._compact_cooldowns
        cfg = self.runner.config
        if not force and (
            self.compact_suppressed or cooldowns.is_cooling_down(self.session_id, cfg)
        ):
            return None
        model_context = await self.runner.store.get_model_context(self.session_id)
        if not model_context.tail:
            return None
        await self.runner.model.prepare()
        if not compactor.should_compact(
            model_context, model=self.runner.model, pending=pending, force=force
        ):
            return None
        return model_context

    async def _run_compactor(
        self, model_context: ModelContext, *, force: bool, keep_recent: bool = True
    ) -> tuple[bool, CompactionRecord | None]:
        assert self.runner.compactor is not None
        base_request = self.build_request((), await self.runner.tools.get_tools())
        cfg = self.runner.config
        for attempt in range(cfg.max_retries + 1):
            try:
                return True, await self.runner.compactor.compact(
                    model_context,
                    model=self.runner.model,
                    base_request=base_request,
                    force=force,
                    keep_recent=keep_recent,
                )
            except Exception as exc:
                await self.runner.observer.on_error(self.session_id, exc)
                if (
                    isinstance(exc, TransientModelError)
                    and attempt < cfg.max_retries
                    and (delay := _compute_retry_delay(exc, cfg, attempt + 1))
                    is not None
                ):
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                return False, None
        return False, None

    def _offload_ctx(self, call: ToolCall) -> OffloadContext:
        return OffloadContext(
            tool_name=call.name,
            tool_call_id=call.id,
            session_id=self.session_id,
            workspace=self.workspace,
            tool_args=dict(self.ctx.tool_args),
            state=self.ctx.state,
        )

    def _drain_interjections(self) -> InterjectionEvent | None:
        if self.ctx.inbox and (items := self.ctx.inbox.drain_interjections()):
            return InterjectionEvent(session_id=self.session_id, messages=tuple(items))
        return None

    async def _flush_interjections(self) -> InterjectionEvent | None:
        if (interjection := self._drain_interjections()) is None:
            return None
        await self._append(interjection.messages)
        return await self.emit(interjection)

    async def _append(
        self, messages: Sequence[Message], *, workspace: str | None = None
    ) -> None:
        await self.runner.store.append_messages(
            self.session_id, messages, workspace=workspace
        )

    async def _load_messages(self) -> list[Message]:
        return list(
            (await self.runner.store.get_model_context(self.session_id)).messages
        )


class CompactCooldownTracker:
    def __init__(self) -> None:
        self._entries: dict[str, _CooldownEntry] = {}

    def is_cooling_down(self, session_id: str, cfg: RunnerConfig) -> bool:
        if cfg.compact_failure_threshold <= 0 or cfg.compact_cooldown <= 0:
            return False
        entry = self._entries.get(session_id)
        if entry is None or entry.until <= 0.0:
            return False
        if time.monotonic() < entry.until:
            return True
        self._entries.pop(session_id, None)
        return False

    def record_failure(self, session_id: str, cfg: RunnerConfig) -> None:
        if cfg.compact_failure_threshold <= 0 or cfg.compact_cooldown <= 0:
            return
        entry = self._entries.pop(session_id, None) or _CooldownEntry()
        entry.failures += 1
        if entry.failures >= cfg.compact_failure_threshold:
            entry.until = time.monotonic() + cfg.compact_cooldown
        self._entries[session_id] = entry
        if len(self._entries) > _MAX_COOLDOWN_ENTRIES:
            self._entries.pop(next(iter(self._entries)))

    def record_success(self, session_id: str) -> None:
        self._entries.pop(session_id, None)


def persist_workspace(ctx: RunContext, workspace: str) -> str | None:
    return str(ctx.workspace) if ctx.workspace is not None else (workspace or None)


def dangling_tool_calls(messages: Sequence[Message]) -> list[ToolCall]:
    answered: set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, ToolResultMessage):
            answered.add(msg.tool_call_id)
        elif isinstance(msg, AssistantMessage):
            return [call for call in msg.tool_calls if call.id not in answered]
        else:
            return []
    return []


def add_usage(total: Usage | None, delta: Usage | None) -> Usage | None:
    if delta is None:
        return total
    return delta if total is None else total + delta


_MAX_COOLDOWN_ENTRIES = 1024


@dataclass
class _LoopState:
    compact_due: bool = True
    last_assistant: AssistantMessage | None = None
    tool_truncation_reminder: str | None = None
    continuations: int = 0
    retries: int = 0
    malformed_retried: bool = False
    overflow_retried: bool = False
    stop_hook_active: bool = False


@dataclass
class _CooldownEntry:
    failures: int = 0
    until: float = 0.0


def _normalize_user_input(
    user_input: str | UserMessage | Sequence[UserMessage],
) -> tuple[list[UserMessage], UserMessage]:
    if isinstance(user_input, str):
        batch = [UserMessage.from_content(user_input)]
    elif isinstance(user_input, UserMessage):
        batch = [user_input]
    else:
        batch = list(user_input)
        if not batch:
            raise ValueError("user_input sequence must not be empty")
    return batch[:-1], batch[-1]


def _last_assistant_message(messages: Sequence[Message]) -> AssistantMessage | None:
    return next(
        (m for m in reversed(messages) if isinstance(m, AssistantMessage)), None
    )


def _is_malformed_call(call: ToolCall) -> bool:
    return not call.id.strip() or not call.name.strip()


def _strip_malformed_calls(message: AssistantMessage) -> AssistantMessage:
    return replace(
        message,
        tool_calls=tuple(
            call for call in message.tool_calls if not _is_malformed_call(call)
        ),
    )


def _authorized_targets(
    pending: PendingInteraction,
    response: InteractionResponse,
    dangling: Sequence[ToolCall],
) -> tuple[list[ToolCall], dict[str, ToolOutcome]]:
    by_id = {call.id: call for call in dangling}
    targets: list[ToolCall] = []
    rejected: dict[str, ToolOutcome] = {}
    for pos, cid in enumerate(pending.tool_call_ids):
        if (call := by_id.get(cid)) is None:
            continue
        targets.append(call)
        decision = resolve_batch_decision(response, call.id, pos)
        if decision not in APPROVE_DECISIONS:
            rejected[call.id] = rejected_outcome(call, response, decision)
    return targets, rejected


def _stopped_call_results(
    pending: PendingInteraction,
    response: InteractionResponse,
    dangling: Sequence[ToolCall],
) -> list[tuple[ToolCall, ToolResult]]:
    target_pos = {cid: i for i, cid in enumerate(pending.tool_call_ids)}
    return [
        (call, _stopped_call_result(pending, response, call, target_pos.get(call.id)))
        for call in dangling
    ]


def _tool_interaction_result(response: InteractionResponse) -> ToolResult:
    if "answer" in response.data:
        answer = str(response.data["answer"])
    elif response.data:
        answer = json.dumps(response.data, ensure_ascii=False)
    else:
        answer = response.decision
    return ToolResult.text(answer, is_error=response.decision == "cancel")


def _stopped_call_result(
    pending: PendingInteraction,
    response: InteractionResponse,
    call: ToolCall,
    batch_pos: int | None,
) -> ToolResult:
    if batch_pos is None:
        return ToolResult.error("Turn stopped.")
    if pending.stage == "authorize":
        return rejected_outcome(
            call, response, resolve_batch_decision(response, call.id, batch_pos)
        ).result
    return _tool_interaction_result(response)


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


def _compute_retry_delay(
    exc: TransientModelError, cfg: RunnerConfig, attempt: int
) -> float | None:
    if exc.retry_after is not None:
        return exc.retry_after if exc.retry_after <= cfg.retry_max_delay else None
    cap = min(cfg.retry_delay * (2 ** (attempt - 1)), cfg.retry_max_delay)
    return random.uniform(cap * 0.5, cap) if cap > 0 else 0.0


def _output_limit(request: ModelRequest, message: AssistantMessage) -> int | None:
    if request.max_tokens and request.max_tokens > 0:
        return request.max_tokens
    if message.usage and message.usage.output_tokens > 0:
        return message.usage.output_tokens
    return None


def _render_limit_prompt(template: str, limit: int | None) -> str:
    return template.replace("{limit_hint}", f"（{limit} tokens）" if limit else "")
