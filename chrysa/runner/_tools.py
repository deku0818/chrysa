from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, assert_never

from chrysa.hooks.schema import HookBlock
from chrysa.interaction.base import Allow, Ask, Deny, InteractionChannel
from chrysa.tools.base import Tool, ToolContext, ToolResult
from chrysa.types.events import (
    InteractionRequestedEvent,
    InteractionResolvedEvent,
    RuntimeEvent,
    ToolCallStartEvent,
)
from chrysa.types.interaction import (
    APPROVE_DECISIONS,
    InteractionRequest,
    InteractionResponse,
    PauseSignal,
    PendingInteraction,
)
from chrysa.types.messages import Message, ToolCall, ToolResultMessage

if TYPE_CHECKING:
    from chrysa.runner.engine import _SessionTurn


@dataclass(frozen=True)
class ToolOutcome:
    result: ToolResult
    executed: bool = False
    stop: bool = False
    rejected_by_user: bool = False


@dataclass(frozen=True)
class _ApprovalPrompt:
    channel: InteractionChannel
    request: InteractionRequest


CallOutcome = ToolOutcome | PauseSignal
IndexedBatchItem = tuple[int, ToolCall, _ApprovalPrompt]


def to_result_message(call: ToolCall, result: ToolResult) -> ToolResultMessage:
    return ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=result.content,
        is_error=result.is_error,
        meta=result.meta,
    )


def should_stop_after_tools(outcomes: Sequence[ToolOutcome]) -> bool:
    return any(out.stop for out in outcomes) or (
        not any(out.executed for out in outcomes)
        and any(out.rejected_by_user for out in outcomes)
    )


def resolve_batch_decision(reply: InteractionResponse, pos: int) -> str:
    decisions = reply.data.get("decisions")
    if isinstance(decisions, list) and pos < len(decisions):
        return str(decisions[pos])
    return reply.decision


def rejected_outcome(
    call: ToolCall, reply: InteractionResponse, decision: str | None = None
) -> ToolOutcome:
    dec = decision if decision is not None else reply.decision
    reason = reply.data.get("reason") or f"Tool '{call.name}' rejected ({dec})."
    return ToolOutcome(
        ToolResult.error(str(reason)), stop=reply.stop, rejected_by_user=True
    )


@dataclass
class ToolBatchExecution:
    """Executes one assistant turn's tool calls concurrently while streaming
    intermediate lifecycle and interaction events onto ``queue``."""

    turn: _SessionTurn
    history: tuple[Message, ...]
    tool_map: dict[str, Tool]
    queue: asyncio.Queue[RuntimeEvent | None] = field(default_factory=asyncio.Queue)
    semaphore: asyncio.Semaphore | None = field(init=False)

    def __post_init__(self) -> None:
        limit = self.turn.runner.config.max_tool_concurrency
        self.semaphore = asyncio.Semaphore(limit) if limit is not None else None

    async def run(
        self,
        calls: Sequence[ToolCall],
        *,
        authorized: bool = False,
        pre_outcomes: Mapping[str, ToolOutcome] | None = None,
    ) -> list[CallOutcome]:
        resolved = pre_outcomes or {}
        runner = self.turn.runner
        try:
            if (
                not authorized
                and not resolved
                and runner.config.batch_tool_approvals
                and runner.interaction is not None
            ):
                return await self._run_batched(calls)
            return list(
                await asyncio.gather(
                    *(
                        self._run_single(
                            call, authorized=authorized, pre_outcomes=resolved
                        )
                        for call in calls
                    )
                )
            )
        finally:
            await self.queue.put(None)

    async def _run_single(
        self,
        call: ToolCall,
        *,
        authorized: bool,
        pre_outcomes: Mapping[str, ToolOutcome],
    ) -> CallOutcome:
        if (pre := pre_outcomes.get(call.id)) is not None:
            return pre
        if not authorized:
            match await self._evaluate_gate(call):
                case ToolOutcome() as denied:
                    return denied
                case _ApprovalPrompt(channel=channel, request=request):
                    if (
                        outcome := await self._prompt_approval(channel, call, request)
                    ) is not None:
                        return outcome
        return await self._invoke_call(call)

    async def _run_batched(self, calls: Sequence[ToolCall]) -> list[CallOutcome]:
        gates = await asyncio.gather(*(self._evaluate_gate(call) for call in calls))
        outcomes: dict[int, CallOutcome] = {}
        approval_batch: list[IndexedBatchItem] = []
        tasks: list[Awaitable[list[tuple[int, CallOutcome]]]] = []

        for idx, (call, gate) in enumerate(zip(calls, gates, strict=True)):
            match gate:
                case None:
                    tasks.append(self._invoke_indexed(idx, call))
                case ToolOutcome():
                    outcomes[idx] = gate
                case _ApprovalPrompt(request=req) if req.kind == "tool_approval":
                    approval_batch.append((idx, call, gate))
                case _ApprovalPrompt():
                    tasks.append(self._prompt_and_invoke(idx, call, gate))

        if approval_batch:
            tasks.append(self._run_approval_batch(approval_batch))
        if tasks:
            for chunk in await asyncio.gather(*tasks):
                outcomes.update(chunk)
        return [outcomes[i] for i in range(len(calls))]

    async def _invoke_indexed(
        self, idx: int, call: ToolCall
    ) -> list[tuple[int, CallOutcome]]:
        return [(idx, await self._invoke_call(call))]

    async def _prompt_and_invoke(
        self, idx: int, call: ToolCall, prompt: _ApprovalPrompt
    ) -> list[tuple[int, CallOutcome]]:
        outcome = await self._prompt_approval(prompt.channel, call, prompt.request)
        return [
            (idx, outcome if outcome is not None else await self._invoke_call(call))
        ]

    async def _run_approval_batch(
        self, approval_batch: Sequence[IndexedBatchItem]
    ) -> list[tuple[int, CallOutcome]]:
        _, first_call, first_prompt = approval_batch[0]
        reply = await self._request_interaction(
            first_prompt.channel,
            PendingInteraction(
                request=_merge_approval_request(approval_batch),
                tool_call_id=first_call.id,
                stage="authorize",
                tool_call_ids=tuple(call.id for _, call, _ in approval_batch),
            ),
        )
        if isinstance(reply, PauseSignal):
            return [(idx, reply) for idx, _, _ in approval_batch]

        batch_outcomes: list[tuple[int, CallOutcome]] = []
        approved_tasks: list[Awaitable[list[tuple[int, CallOutcome]]]] = []

        for pos, (idx, call, _) in enumerate(approval_batch):
            decision = resolve_batch_decision(reply, pos)
            if decision in APPROVE_DECISIONS:
                approved_tasks.append(self._invoke_indexed(idx, call))
            else:
                batch_outcomes.append((idx, rejected_outcome(call, reply, decision)))

        if approved_tasks:
            for chunk in await asyncio.gather(*approved_tasks):
                batch_outcomes.extend(chunk)
        return batch_outcomes

    async def _evaluate_gate(
        self, call: ToolCall
    ) -> ToolOutcome | _ApprovalPrompt | None:
        runner = self.turn.runner
        hook_result = await runner.hooks.dispatch_first(
            self.turn.hook_ctx(
                "PreToolUse",
                self.history,
                {
                    "tool_name": call.name,
                    "tool_call_id": call.id,
                    "arguments": call.arguments,
                },
            )
        )
        if isinstance(hook_result, HookBlock):
            return ToolOutcome(
                ToolResult.error(
                    hook_result.reason or f"Tool '{call.name}' blocked by hook."
                )
            )

        decision = await runner.authorizer.authorize(call, self._build_tool_ctx(call))
        match decision:
            case Allow():
                return None
            case Deny():
                return ToolOutcome(
                    ToolResult.error(decision.reason or f"Tool '{call.name}' denied.")
                )
            case Ask():
                if runner.interaction is None:
                    return ToolOutcome(
                        ToolResult.error(
                            "Tool requires approval but no InteractionChannel is configured."
                        )
                    )
                return _ApprovalPrompt(runner.interaction, decision.request)
            case _:
                assert_never(decision)

    async def _prompt_approval(
        self, channel: InteractionChannel, call: ToolCall, request: InteractionRequest
    ) -> CallOutcome | None:
        reply = await self._request_interaction(
            channel,
            PendingInteraction(
                request=request, tool_call_id=call.id, stage="authorize"
            ),
        )
        if isinstance(reply, PauseSignal):
            return reply
        return None if reply.approved else rejected_outcome(call, reply)

    async def _request_interaction(
        self, channel: InteractionChannel, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal:
        await self.queue.put(InteractionRequestedEvent(pending=pending))
        reply = await channel.request(self.turn.session_id, pending)
        if isinstance(reply, InteractionResponse):
            await self.queue.put(
                InteractionResolvedEvent(
                    interaction_id=reply.interaction_id, decision=reply.decision
                )
            )
        return reply

    async def _invoke_call(self, call: ToolCall) -> CallOutcome:
        async with self.semaphore if self.semaphore is not None else nullcontext():
            await self.queue.put(
                ToolCallStartEvent(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    arguments=call.arguments,
                )
            )
            tool = self.tool_map.get(call.name)
            if tool is None:
                return ToolOutcome(ToolResult.error(f"Unknown tool: {call.name}"))

            runner = self.turn.runner
            channel = runner.interaction
            pauses: list[PauseSignal] = []
            stopped = False

            async def request_interaction(
                req: InteractionRequest,
            ) -> InteractionResponse | PauseSignal:
                nonlocal stopped
                assert channel is not None
                reply = await self._request_interaction(
                    channel,
                    PendingInteraction(request=req, tool_call_id=call.id, stage="tool"),
                )
                if isinstance(reply, PauseSignal):
                    pauses.append(reply)
                elif reply.stop:
                    stopped = True
                return reply

            await runner.observer.on_tool_start(self.turn.session_id, call)
            result = await tool.execute(
                call.arguments,
                self._build_tool_ctx(
                    call, request_interaction if channel is not None else None
                ),
            )
            return (
                pauses[0]
                if pauses
                else ToolOutcome(result, executed=True, stop=stopped)
            )

    def _build_tool_ctx(
        self,
        call: ToolCall,
        request_interaction: Callable[
            [InteractionRequest], Awaitable[InteractionResponse | PauseSignal]
        ]
        | None = None,
    ) -> ToolContext:
        return ToolContext(
            session_id=self.turn.session_id,
            tool_call_id=call.id,
            tool_args=dict(self.turn.ctx.tool_args),
            state=self.turn.ctx.state,
            request_interaction=request_interaction,
        )


def _merge_approval_request(
    approval_batch: Sequence[IndexedBatchItem],
) -> InteractionRequest:
    if len(approval_batch) == 1:
        return approval_batch[0][2].request
    merged: list[dict[str, Any]] = []
    for _, call, prompt in approval_batch:
        items = prompt.request.payload.get("tool_calls")
        if isinstance(items, list) and items:
            merged.extend(items)
        else:
            merged.append({"id": call.id, "name": call.name, "args": call.arguments})
    return InteractionRequest(
        kind="tool_approval",
        payload={"type": "tool_approval", "tool_calls": merged},
    )
