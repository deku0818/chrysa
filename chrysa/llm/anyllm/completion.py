from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from typing import Any, Literal

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMessages,
    WireMode,
    apply_tail_cache_control,
    dump_json_args,
    extract_sources,
    extract_usage,
    media_url,
    merge_extra,
    request_options,
    system_content,
    tools_wire,
)
from chrysa.llm.base import (
    ModelCompletedEvent,
    ModelRequest,
    ModelStreamEvent,
    ToolSpec,
)
from chrysa.types.events import (
    SearchEndEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallGeneratingEvent,
    UsageEvent,
)
from chrysa.types.messages import (
    AssistantMessage,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    Message,
    ServerToolResultBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    Usage,
    UserMessage,
)


def _content(blocks: Sequence[ContentBlock]) -> str | list[dict[str, Any]]:
    if len(blocks) == 1 and isinstance(blocks[0], TextBlock):
        return blocks[0].text
    parts: list[dict[str, Any]] = []
    for b in blocks:
        if isinstance(b, TextBlock):
            parts.append({"type": "text", "text": b.text})
        elif isinstance(b, ImageBlock):
            parts.append({"type": "image_url", "image_url": {"url": media_url(b)}})
        elif isinstance(b, DocumentBlock):
            entry: dict[str, Any] = {"file_data": media_url(b)}
            if b.filename:
                entry["filename"] = b.filename
            parts.append({"type": "file", "file": entry})
    return parts or ""


ReasoningField = Literal["reasoning", "reasoning_content"]

_DETAIL_TEXT_FIELDS = {
    "reasoning.text": "text",
    "reasoning.summary": "summary",
    "summary": "summary",
}
_DETAIL_IDENTITY = ("id", "index", "format", "signature")


def _merge_reasoning_details(
    batches: Sequence[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for batch in batches:
        for item in batch:
            prev = merged[-1] if merged else {}
            field_name = _DETAIL_TEXT_FIELDS.get(str(item.get("type") or ""))
            conflict = any(
                prev.get(k) not in (None, "")
                and item.get(k) not in (None, "")
                and prev[k] != item[k]
                for k in _DETAIL_IDENTITY
            )
            if not field_name or prev.get("type") != item.get("type") or conflict:
                merged.append(deepcopy(item))
                continue
            combined = str(prev.get(field_name) or "") + str(item.get(field_name) or "")
            prev.update(
                deepcopy(
                    {
                        k: v
                        for k, v in item.items()
                        if k not in _DETAIL_IDENTITY or v not in (None, "")
                    }
                )
            )
            prev[field_name] = combined
    return [
        {k: v for k, v in item.items() if k != "index"}
        if item.get("type") in {"summary", "encrypted"}
        else item
        for item in merged
    ]


def _detail_thinking_text(items: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        field_name = _DETAIL_TEXT_FIELDS.get(str(item.get("type") or ""))
        if field_name and (piece := item.get(field_name)):
            parts.append(str(piece))
    return "".join(parts)


def _assistant_entry(
    msg: AssistantMessage,
    *,
    reasoning_field: ReasoningField = "reasoning",
    require_reasoning_content: bool = False,
) -> dict[str, Any]:
    text_parts = [b.text for b in msg.content if isinstance(b, TextBlock)]
    thinking_blocks = [b for b in msg.content if isinstance(b, ThinkingBlock)]
    entry: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else None,
    }
    extra = deepcopy(msg.provider_extra)
    details = extra.pop("reasoning_details", None)
    if isinstance(details, list) and details:
        entry["reasoning_details"] = details

    reasoning_text = "".join(b.text for b in thinking_blocks if b.text)
    if reasoning_text:
        if reasoning_field == "reasoning_content":
            entry["reasoning_content"] = reasoning_text
        else:
            entry["reasoning"] = {"content": reasoning_text}
    elif (
        require_reasoning_content
        and msg.tool_calls
        and "reasoning_details" not in entry
    ):
        entry["reasoning_content"] = " "

    sig = next((b.signature for b in thinking_blocks if b.signature), "")
    if sig:
        extra.setdefault("anthropic", {})["signature"] = sig
    if extra:
        entry["extra_content"] = extra
    if msg.tool_calls:
        entry["tool_calls"] = [_tool_call_entry(tc) for tc in msg.tool_calls]
    return entry


def _tool_call_entry(tc: ToolCall) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": tc.id,
        "type": "function",
        "function": {"name": tc.name, "arguments": dump_json_args(tc.arguments)},
    }
    if tc.extra:
        entry["extra_content"] = deepcopy(tc.extra)
    return entry


def _message_entry(
    msg: Message,
    *,
    reasoning_field: ReasoningField = "reasoning",
    require_reasoning_content: bool = False,
) -> dict[str, Any]:
    if isinstance(msg, UserMessage):
        return {"role": "user", "content": _content(msg.wire_content)}
    if isinstance(msg, AssistantMessage):
        return _assistant_entry(
            msg,
            reasoning_field=reasoning_field,
            require_reasoning_content=require_reasoning_content,
        )
    return {
        "role": "tool",
        "tool_call_id": msg.tool_call_id,
        "content": _content(msg.content),
    }


def _is_empty_assistant(entry: dict[str, Any]) -> bool:
    return (
        entry.get("role") == "assistant"
        and entry.get("content") is None
        and "tool_calls" not in entry
        and "reasoning" not in entry
        and "reasoning_content" not in entry
        and "reasoning_details" not in entry
    )


def _messages(
    request: ModelRequest,
    messages: Sequence[Message],
    *,
    reasoning_field: ReasoningField = "reasoning",
    require_reasoning_content: bool = False,
) -> WireMessages:
    system = system_content(request)
    wire: WireMessages = [{"role": "system", "content": system}] if system else []
    for m in messages:
        entry = _message_entry(
            m,
            reasoning_field=reasoning_field,
            require_reasoning_content=require_reasoning_content,
        )
        if not _is_empty_assistant(entry):
            wire.append(entry)
    apply_tail_cache_control(wire, request.cache_control)
    return wire


def _tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": deepcopy(spec.parameters),
        },
    }


def encode(
    model: str,
    request: ModelRequest,
    messages: Sequence[Message],
    *,
    reasoning_field: ReasoningField = "reasoning",
    require_reasoning_content: bool = False,
) -> dict[str, Any]:
    options = request_options(request)
    if request.reasoning_effort is not None:
        options["reasoning_effort"] = request.reasoning_effort
    return dict(
        model=model,
        messages=_messages(
            request,
            messages,
            reasoning_field=reasoning_field,
            require_reasoning_content=require_reasoning_content,
        ),
        tools=tools_wire(request, _tool),
        tool_choice=request.tool_choice,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        response_format=request.response_format,
        stream=True,
        **options,
    )


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    return await client.acompletion(**kwargs)


def _server_blocks(
    extra: dict[str, Any],
) -> tuple[list[ContentBlock], list[SearchEndEvent]]:
    blocks: list[ContentBlock] = []
    events: list[SearchEndEvent] = []
    anthropic_extra = extra.get("anthropic")
    if not isinstance(anthropic_extra, dict):
        return blocks, events
    for item in anthropic_extra.get("content_blocks") or ():
        if not isinstance(item, dict):
            continue
        btype = item.get("type")
        if btype == "server_tool_use":
            blocks.append(
                ServerToolUseBlock(
                    id=str(item.get("id", "")),
                    name=str(item.get("name", "")),
                    input=dict(item.get("input") or {}),
                )
            )
        elif btype == "web_search_tool_result":
            sources = extract_sources(item.get("content"))
            tid = str(item.get("tool_use_id", ""))
            blocks.append(
                ServerToolResultBlock(
                    tool_use_id=tid, name="web_search", sources=sources, raw=dict(item)
                )
            )
            events.append(SearchEndEvent(call_id=tid, sources=sources))
    return blocks, events


async def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    detail_batches: list[list[dict[str, Any]]] = []
    calls: dict[int, PendingCall] = {}
    provider_extra: dict[str, Any] = {}
    server_blocks: list[ContentBlock] = []
    finish_reason = ""
    usage: Usage | None = None

    async for chunk in raw_stream:
        raw_usage = getattr(chunk, "usage", None)
        if raw_usage is not None:
            usage = extract_usage(raw_usage)
            yield UsageEvent(usage=usage)

        choices = getattr(chunk, "choices", None) or ()
        if not choices:
            continue
        choice = choices[0]
        if getattr(choice, "finish_reason", None):
            finish_reason = str(choice.finish_reason)

        delta = getattr(choice, "delta", None)
        if delta is None:
            continue

        r_text = getattr(getattr(delta, "reasoning", None), "content", None)
        if r_text:
            thinking_parts.append(r_text)
            yield ThinkingDeltaEvent(delta=r_text)

        raw_details = getattr(delta, "reasoning_details", None)
        if isinstance(raw_details, list):
            dicts = [item for item in raw_details if isinstance(item, dict)]
            if dicts:
                detail_batches.append(dicts)
                if not r_text and (detail_text := _detail_thinking_text(dicts)):
                    thinking_parts.append(detail_text)
                    yield ThinkingDeltaEvent(delta=detail_text)

        content = getattr(delta, "content", None)
        if content:
            text_parts.append(content)
            yield TextDeltaEvent(delta=content)

        delta_extra = getattr(delta, "extra_content", None)
        if isinstance(delta_extra, dict) and delta_extra:
            merge_extra(provider_extra, delta_extra)
            srv_blocks, srv_events = _server_blocks(delta_extra)
            server_blocks.extend(srv_blocks)
            for srv_ev in srv_events:
                yield srv_ev

        for tc_delta in getattr(delta, "tool_calls", None) or ():
            raw_idx = getattr(tc_delta, "index", None)
            raw_id = str(getattr(tc_delta, "id", "") or "")
            if raw_idx is not None:
                idx = int(raw_idx)
            elif raw_id:
                existing = next((k for k, v in calls.items() if v.id == raw_id), None)
                idx = existing if existing is not None else (max(calls, default=-1) + 1)
            else:
                idx = max(calls, default=0)
            call = calls.setdefault(idx, PendingCall())
            if raw_id:
                call.id = raw_id
            fn = getattr(tc_delta, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    call.name += str(fn.name)
                if getattr(fn, "arguments", None):
                    arg_piece = str(fn.arguments)
                    call.args.append(arg_piece)
                    yield ToolCallGeneratingEvent(
                        tool_call_id=call.id or f"idx_{idx}",
                        tool_name=call.name,
                        arguments_delta=arg_piece,
                    )
            tc_extra = getattr(tc_delta, "extra_content", None)
            if isinstance(tc_extra, dict) and tc_extra:
                merge_extra(call.extra, tc_extra)

    if detail_batches:
        provider_extra["reasoning_details"] = _merge_reasoning_details(detail_batches)

    blocks: list[ContentBlock] = []
    anthropic_extra = provider_extra.get("anthropic")
    sig = (
        str(anthropic_extra.get("signature") or "")
        if isinstance(anthropic_extra, dict)
        else ""
    )
    if thinking_parts or sig:
        blocks.append(ThinkingBlock(text="".join(thinking_parts), signature=sig))
    blocks.extend(server_blocks)
    if text_parts:
        blocks.append(TextBlock("".join(text_parts)))

    tool_calls = tuple(
        ToolCall(
            id=call.id or f"call_{idx}",
            name=call.name,
            arguments=call.arguments,
            extra=call.extra,
        )
        for idx, call in sorted(calls.items())
        if call.name
    )
    yield ModelCompletedEvent(
        message=AssistantMessage(
            content=tuple(blocks),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
            origin=origin,
            provider_extra=provider_extra,
        )
    )


MODE = WireMode(encode=encode, send=send, decode=decode)
