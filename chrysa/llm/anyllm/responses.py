from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from typing import Any

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMode,
    dump_json_args,
    extract_usage,
    media_url,
    parse_json_args,
    request_options,
    tools_wire,
)
from chrysa.llm.base import (
    ModelCompletedEvent,
    ModelRequest,
    ModelStreamEvent,
    ToolSpec,
)
from chrysa.types.events import (
    SearchStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallGeneratingEvent,
    UsageEvent,
)
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    ImageBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    Usage,
    UserMessage,
)

_REASONING_DELTAS = (
    "response.reasoning_summary_text.delta",
    "response.reasoning_text.delta",
)


def _text(blocks: Sequence[ContentBlock]) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def _user_parts(blocks: Sequence[ContentBlock]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for b in blocks:
        if isinstance(b, TextBlock):
            parts.append({"type": "input_text", "text": b.text})
        elif isinstance(b, ImageBlock):
            parts.append({"type": "input_image", "image_url": media_url(b)})
    return parts


def _input_items(messages: Sequence[Message]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            items.append({"role": "user", "content": _user_parts(msg.wire_content)})
        elif isinstance(msg, AssistantMessage):
            text = _text(msg.content)
            if text:
                items.append({"role": "assistant", "content": text})
            items.extend(
                {
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": dump_json_args(tc.arguments),
                }
                for tc in msg.tool_calls
            )
        else:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": _text(msg.content),
                }
            )
    return items


def _tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": deepcopy(spec.parameters),
    }


def encode(
    model: str, request: ModelRequest, messages: Sequence[Message]
) -> dict[str, Any]:
    options = request_options(request)
    if request.reasoning_effort and request.reasoning_effort != "auto":
        options.setdefault("reasoning", {"effort": request.reasoning_effort})
    return dict(
        model=model,
        input_data=_input_items(messages),
        instructions=request.system_prompt,
        tools=tools_wire(request, _tool),
        tool_choice=request.tool_choice,
        max_output_tokens=request.max_tokens,
        temperature=request.temperature,
        response_format=request.response_format,
        stream=True,
        **options,
    )


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    return await client.aresponses(**kwargs)


def _finished_call(item: Any, pending: PendingCall) -> ToolCall:
    raw_args = getattr(item, "arguments", None)
    return ToolCall(
        id=str(getattr(item, "call_id", "") or pending.id),
        name=str(getattr(item, "name", "") or pending.name),
        arguments=(
            parse_json_args(raw_args)
            if isinstance(raw_args, str)
            else pending.arguments
        ),
    )


async def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    pending: dict[str, PendingCall] = {}
    finish_reason = "stop"
    usage: Usage | None = None

    async for ev in raw_stream:
        etype = getattr(ev, "type", "")
        if etype == "response.output_text.delta":
            delta = getattr(ev, "delta", "")
            if delta:
                text_parts.append(delta)
                yield TextDeltaEvent(delta=delta)
        elif etype in _REASONING_DELTAS:
            delta = getattr(ev, "delta", "")
            if delta:
                thinking_parts.append(delta)
                yield ThinkingDeltaEvent(delta=delta)
        elif etype == "response.output_item.added":
            item = getattr(ev, "item", None)
            itype = getattr(item, "type", "")
            if itype == "function_call":
                item_id = str(getattr(item, "id", "") or "")
                pending[item_id] = PendingCall(
                    id=str(getattr(item, "call_id", "") or item_id),
                    name=str(getattr(item, "name", "") or ""),
                )
            elif itype == "web_search_call":
                yield SearchStartEvent(call_id=str(getattr(item, "id", "")))
        elif etype == "response.function_call_arguments.delta":
            call = pending.get(str(getattr(ev, "item_id", "") or ""))
            delta = str(getattr(ev, "delta", "") or "")
            if call is not None and delta:
                call.args.append(delta)
                yield ToolCallGeneratingEvent(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    arguments_delta=delta,
                )
        elif etype == "response.output_item.done":
            item = getattr(ev, "item", None)
            if getattr(item, "type", "") == "function_call":
                item_id = str(getattr(item, "id", "") or "")
                call = pending.pop(item_id, None) or PendingCall(id=item_id)
                tool_calls.append(_finished_call(item, call))
        elif etype in ("response.completed", "response.incomplete"):
            if etype == "response.incomplete":
                finish_reason = "length"
            elif tool_calls:
                finish_reason = "tool_calls"
            raw_usage = getattr(getattr(ev, "response", None), "usage", None)
            if raw_usage is not None:
                usage = extract_usage(raw_usage)
                yield UsageEvent(usage=usage)

    blocks: list[ContentBlock] = []
    if thinking_parts:
        blocks.append(ThinkingBlock(text="".join(thinking_parts)))
    if text_parts:
        blocks.append(TextBlock("".join(text_parts)))
    yield ModelCompletedEvent(
        message=AssistantMessage(
            content=tuple(blocks),
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
            origin=origin,
        )
    )


MODE = WireMode(encode=encode, send=send, decode=decode)
