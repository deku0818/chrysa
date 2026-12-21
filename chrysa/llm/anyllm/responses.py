from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from typing import Any

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMode,
    dump_json_args,
    extract_sources,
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
    SearchEndEvent,
    SearchStartEvent,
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
        elif isinstance(b, DocumentBlock):
            if b.source_type == "base64":
                parts.append(
                    {
                        "type": "input_file",
                        "filename": "document.pdf",
                        "file_data": media_url(b),
                    }
                )
            else:
                parts.append({"type": "input_file", "file_url": b.data})
    return parts


def _tool_output(blocks: Sequence[ContentBlock]) -> str | list[dict[str, Any]]:
    if any(isinstance(b, ImageBlock | DocumentBlock) for b in blocks):
        return _user_parts(blocks)
    return _text(blocks)


def _input_items(messages: Sequence[Message]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            parts = _user_parts(msg.wire_content)
            if parts:
                items.append({"role": "user", "content": parts})
        elif isinstance(msg, AssistantMessage):
            reasoning_items = msg.provider_extra.get("responses_reasoning")
            if isinstance(reasoning_items, list):
                items.extend(
                    deepcopy(r) for r in reasoning_items if isinstance(r, dict)
                )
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
                    "output": _tool_output(msg.content),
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


def _action_query(action: Any) -> str:
    if action is None:
        return ""
    if query := getattr(action, "query", None) or (
        action.get("query") if isinstance(action, dict) else None
    ):
        return str(query)
    queries = getattr(action, "queries", None) or (
        action.get("queries") if isinstance(action, dict) else None
    )
    if queries:
        return ", ".join(str(q) for q in queries if q)
    url = getattr(action, "url", None) or (
        action.get("url") if isinstance(action, dict) else None
    )
    return str(url or "")


def _search_item_sources(item: Any) -> tuple[dict[str, str], ...]:
    raw_items: list[Any] = []
    results = getattr(item, "results", None)
    if results:
        raw_items.extend(results)
    action = getattr(item, "action", None)
    action_sources = (
        action.get("sources")
        if isinstance(action, dict)
        else getattr(action, "sources", None)
    )
    if action_sources:
        raw_items.extend(action_sources)
    return extract_sources(raw_items)


def _message_citations(item: Any) -> tuple[dict[str, str], ...]:
    citations: list[Any] = []
    for part in getattr(item, "content", None) or ():
        for ann in getattr(part, "annotations", None) or ():
            atype = (
                ann.get("type") if isinstance(ann, dict) else getattr(ann, "type", None)
            )
            if atype == "url_citation":
                citations.append(ann)
    return extract_sources(citations)


def _reasoning_item_dict(item: Any) -> dict[str, Any] | None:
    raw = (
        item.model_dump(exclude_none=True)
        if hasattr(item, "model_dump")
        else (dict(item) if isinstance(item, dict) else None)
    )
    if raw is None:
        raw = {
            k: getattr(item, k)
            for k in ("id", "type", "summary", "encrypted_content")
            if getattr(item, k, None) is not None
        }
    if not raw.get("encrypted_content") and not raw.get("summary"):
        return None
    out: dict[str, Any] = {"type": "reasoning", "summary": raw.get("summary") or []}
    if raw.get("id"):
        out["id"] = raw["id"]
    if raw.get("encrypted_content"):
        out["encrypted_content"] = raw["encrypted_content"]
    return out


async def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    reasoning_items: list[dict[str, Any]] = []
    server_blocks: list[ContentBlock] = []
    tool_calls: list[ToolCall] = []
    pending: dict[str, PendingCall] = {}
    pending_search_ids: list[str] = []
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
                call_id = str(getattr(item, "id", "") or "")
                query = _action_query(getattr(item, "action", None))
                yield SearchStartEvent(call_id=call_id, query=query)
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
            itype = (
                item.get("type", "")
                if isinstance(item, dict)
                else getattr(item, "type", "")
            )
            if itype == "function_call":
                item_id = str(getattr(item, "id", "") or "")
                call = pending.pop(item_id, None) or PendingCall(id=item_id)
                tool_calls.append(_finished_call(item, call))
            elif itype == "web_search_call":
                call_id = str(getattr(item, "id", "") or "")
                query = _action_query(getattr(item, "action", None))
                server_blocks.append(
                    ServerToolUseBlock(
                        id=call_id,
                        name="web_search",
                        input={"query": query} if query else {},
                    )
                )
                sources = _search_item_sources(item)
                if sources:
                    server_blocks.append(
                        ServerToolResultBlock(
                            tool_use_id=call_id, name="web_search", sources=sources
                        )
                    )
                    yield SearchEndEvent(call_id=call_id, sources=sources)
                else:
                    pending_search_ids.append(call_id)
            elif itype == "reasoning":
                if rdict := _reasoning_item_dict(item):
                    reasoning_items.append(rdict)
            elif itype == "message" and pending_search_ids:
                sources = _message_citations(item)
                for cid in pending_search_ids:
                    server_blocks.append(
                        ServerToolResultBlock(
                            tool_use_id=cid, name="web_search", sources=sources
                        )
                    )
                    yield SearchEndEvent(call_id=cid, sources=sources)
                pending_search_ids.clear()
        elif etype in ("response.completed", "response.incomplete"):
            if etype == "response.incomplete":
                finish_reason = "length"
            elif tool_calls:
                finish_reason = "tool_calls"
            raw_usage = getattr(getattr(ev, "response", None), "usage", None)
            if raw_usage is not None:
                usage = extract_usage(raw_usage)
                yield UsageEvent(usage=usage)

    for cid in pending_search_ids:
        server_blocks.append(
            ServerToolResultBlock(tool_use_id=cid, name="web_search", sources=())
        )
        yield SearchEndEvent(call_id=cid, sources=())

    blocks: list[ContentBlock] = []
    if thinking_parts:
        blocks.append(ThinkingBlock(text="".join(thinking_parts)))
    blocks.extend(server_blocks)
    if text_parts:
        blocks.append(TextBlock("".join(text_parts)))
    provider_extra: dict[str, Any] = {}
    if reasoning_items:
        provider_extra["responses_reasoning"] = reasoning_items
    yield ModelCompletedEvent(
        message=AssistantMessage(
            content=tuple(blocks),
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
            origin=origin,
            provider_extra=provider_extra,
        )
    )


MODE = WireMode(encode=encode, send=send, decode=decode)
