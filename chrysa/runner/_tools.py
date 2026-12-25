from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias, assert_never

from chrysa.hooks.schema import HookDeny
from chrysa.interaction.policy import Allow, Ask, Deny, build_approval_request
from chrysa.tools.base import InteractionRequester, Tool, ToolContext, ToolResult
from chrysa.types import (
    APPROVE_DECISIONS,
    InteractionRequest,
    InteractionRequestedEvent,
    InteractionResolvedEvent,
    InteractionResponse,
    Message,
    PauseSignal,
    PendingInteraction,
    RuntimeEvent,
    ToolCall,
    ToolCallStartEvent,
    ToolResultMessage,
)

if TYPE_CHECKING:
    from chrysa.runner._turn import SessionTurn


@dataclass(frozen=True)
class ToolOutcome:
    result: ToolResult
    executed: bool = False
    stop: bool = False
    rejected_by_user: bool = False


CallOutcome: TypeAlias = ToolOutcome | PauseSignal


@dataclass
class ToolBatchExecution:
    """Executes one assistant turn's tool calls concurrently while streaming
    intermediate lifecycle and interaction events onto ``queue``."""

    turn: SessionTurn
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
        approved: bool = False,
        pre_outcomes: Mapping[str, ToolOutcome] | None = None,
    ) -> list[CallOutcome]:
        resolved = pre_outcomes or {}
        runner = self.turn.runner
        try:
            if (
                not approved
                and not resolved
                and runner.config.batch_tool_approvals
                and runner.interaction is not None
            ):
                return await self._run_batched(calls)
            return list(
                await asyncio.gather(
                    *(
                        self._run_single(call, approved=approved, pre_outcomes=resolved)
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
        approved: bool,
        pre_outcomes: Mapping[str, ToolOutcome],
    ) -> CallOutcome:
        if (pre := pre_outcomes.get(call.id)) is not None:
            return pre
        if not approved:
            match await self._evaluate_gate(call):
                case ToolOutcome() as denied:
                    return denied
                case InteractionRequest() as req:
                    return await self._approve_and_invoke(call, req)
        return await self._invoke_call(call)

    async def _run_batched(self, calls: Sequence[ToolCall]) -> list[CallOutcome]:
        gates = await asyncio.gather(*(self._evaluate_gate(call) for call in calls))
        outcomes: dict[int, CallOutcome] = {}
        approval_batch: list[_IndexedApproval] = []
        tasks: list[Awaitable[dict[int, CallOutcome]]] = []

        async def indexed(
            idx: int, coro: Awaitable[CallOutcome]
        ) -> dict[int, CallOutcome]:
            return {idx: await coro}

        for idx, (call, gate) in enumerate(zip(calls, gates, strict=True)):
            match gate:
                case None:
                    tasks.append(indexed(idx, self._invoke_call(call)))
                case ToolOutcome():
                    outcomes[idx] = gate
                case InteractionRequest(kind="tool_approval"):
                    approval_batch.append((idx, call, gate))
                case InteractionRequest():
                    tasks.append(indexed(idx, self._approve_and_invoke(call, gate)))

        if approval_batch:
            tasks.append(self._run_approval_batch(approval_batch))
        for chunk in await asyncio.gather(*tasks):
            outcomes.update(chunk)
        return [outcomes[i] for i in range(len(calls))]

    async def _run_approval_batch(
        self, approval_batch: Sequence[_IndexedApproval]
    ) -> dict[int, CallOutcome]:
        reply = await self._request_interaction(
            PendingInteraction(
                request=_merge_approval_request(approval_batch),
                stage="approval",
                tool_call_ids=tuple(call.id for _, call, _ in approval_batch),
            )
        )
        if isinstance(reply, PauseSignal):
            return {idx: reply for idx, _, _ in approval_batch}

        outcomes: dict[int, CallOutcome] = {}
        approved: list[tuple[int, ToolCall]] = []
        for pos, (idx, call, _) in enumerate(approval_batch):
            decision = resolve_batch_decision(reply, call.id, pos)
            if decision in APPROVE_DECISIONS:
                approved.append((idx, call))
            else:
                outcomes[idx] = rejected_outcome(call, reply, decision)

        if approved:
            results = await asyncio.gather(
                *(self._invoke_call(call) for _, call in approved)
            )
            for (idx, _), outcome in zip(approved, results, strict=True):
                outcomes[idx] = outcome
        return outcomes

    async def _evaluate_gate(
        self, call: ToolCall
    ) -> ToolOutcome | InteractionRequest | None:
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
        if isinstance(hook_result, HookDeny):
            return ToolOutcome(
                ToolResult.error(
                    hook_result.reason or f"Tool '{call.name}' blocked by hook."
                )
            )

        decision = await runner.tool_policy.check(call, self._build_tool_ctx(call))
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
                return decision.request
            case _:
                assert_never(decision)

    async def _approve_and_invoke(
        self, call: ToolCall, request: InteractionRequest
    ) -> CallOutcome:
        reply = await self._request_interaction(
            PendingInteraction(
                request=request,
                stage="approval",
                tool_call_ids=(call.id,),
            )
        )
        if isinstance(reply, PauseSignal):
            return reply
        if not reply.approved:
            return rejected_outcome(call, reply)
        return await self._invoke_call(call)

    async def _request_interaction(
        self, pending: PendingInteraction
    ) -> InteractionResponse | PauseSignal:
        channel = self.turn.runner.interaction
        assert channel is not None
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
            pause: PauseSignal | None = None
            stopped = False

            async def request_interaction(
                req: InteractionRequest,
            ) -> InteractionResponse | PauseSignal:
                nonlocal pause, stopped
                reply = await self._request_interaction(
                    PendingInteraction(
                        request=req, stage="tool", tool_call_ids=(call.id,)
                    )
                )
                if isinstance(reply, PauseSignal):
                    pause = pause or reply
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
            return pause or ToolOutcome(result, executed=True, stop=stopped)

    def _build_tool_ctx(
        self,
        call: ToolCall,
        request_interaction: InteractionRequester | None = None,
    ) -> ToolContext:
        return ToolContext(
            session_id=self.turn.session_id,
            tool_call_id=call.id,
            workspace=self.turn.workspace,
            tool_arguments=dict(self.turn.ctx.tool_arguments),
            state=self.turn.ctx.state,
            request_interaction=request_interaction,
        )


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


def resolve_batch_decision(reply: InteractionResponse, call_id: str, pos: int) -> str:
    decisions = reply.data.get("decisions")
    if isinstance(decisions, Mapping) and call_id in decisions:
        return str(decisions[call_id])
    if (
        isinstance(decisions, Sequence)
        and not isinstance(decisions, (str, bytes))
        and pos < len(decisions)
    ):
        return str(decisions[pos])
    return reply.decision


def rejected_outcome(
    call: ToolCall, reply: InteractionResponse, decision: str | None = None
) -> ToolOutcome:
    resolved = decision if decision is not None else reply.decision
    reason = reply.data.get("reason") or f"Tool '{call.name}' rejected ({resolved})."
    return ToolOutcome(
        ToolResult.error(str(reason)), stop=reply.stop, rejected_by_user=True
    )


_IndexedApproval: TypeAlias = tuple[int, ToolCall, InteractionRequest]


def _merge_approval_request(
    approval_batch: Sequence[_IndexedApproval],
) -> InteractionRequest:
    if len(approval_batch) == 1:
        return approval_batch[0][2]
    merged: list[dict[str, Any]] = []
    for _, call, request in approval_batch:
        items = request.payload.get("tool_calls")
        if isinstance(items, list) and items:
            merged.extend(items)
        else:
            merged.extend(build_approval_request((call,)).payload["tool_calls"])
    return InteractionRequest(
        kind="tool_approval",
        payload={"tool_calls": merged},
    )
