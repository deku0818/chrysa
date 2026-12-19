from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from typing import Any

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMessages,
    WireMode,
    apply_tail_cache_control,
    dump_json_args,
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


def _assistant_entry(msg: AssistantMessage) -> dict[str, Any]:
    text_parts = [b.text for b in msg.content if isinstance(b, TextBlock)]
    thinking_blocks = [b for b in msg.content if isinstance(b, ThinkingBlock)]
    entry: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else None,
    }
    reasoning_text = "".join(b.text for b in thinking_blocks if b.text)
    if reasoning_text:
        entry["reasoning"] = {"content": reasoning_text}
    extra = deepcopy(msg.provider_extra)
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


def _message_entry(msg: Message) -> dict[str, Any]:
    if isinstance(msg, UserMessage):
        return {"role": "user", "content": _content(msg.wire_content)}
    if isinstance(msg, AssistantMessage):
        return _assistant_entry(msg)
    return {
        "role": "tool",
        "tool_call_id": msg.tool_call_id,
        "content": _content(msg.content),
    }


def _messages(request: ModelRequest, messages: Sequence[Message]) -> WireMessages:
    system = system_content(request)
    wire: WireMessages = [{"role": "system", "content": system}] if system else []
    wire.extend(_message_entry(m) for m in messages)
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
    model: str, request: ModelRequest, messages: Sequence[Message]
) -> dict[str, Any]:
    options = request_options(request)
    if request.reasoning_effort is not None:
        options["reasoning_effort"] = request.reasoning_effort
    return dict(
        model=model,
        messages=_messages(request, messages),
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
            sources = tuple(
                {"title": str(r.get("title", "")), "url": str(r.get("url", ""))}
                for r in (item.get("content") or ())
                if isinstance(r, dict) and r.get("url")
            )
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
            idx = getattr(tc_delta, "index", 0) or 0
            call = calls.setdefault(idx, PendingCall())
            if getattr(tc_delta, "id", None):
                call.id = str(tc_delta.id)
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
