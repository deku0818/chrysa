from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from any_llm import AnyLLM
from any_llm.utils.structured_output import is_structured_output_type

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMode,
    decode_stream,
    dump_json_args,
    extract_sources,
    extract_usage,
    media_url,
    parse_json_args,
    request_options,
    tools_wire,
)
from chrysa.llm.base import ModelCompletedEvent, ModelRequest, ModelStreamEvent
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
    ToolResultMessage,
    ToolSpec,
    Usage,
    UserMessage,
    blocks_text,
    has_media,
)

_REASONING_DELTAS = (
    "response.reasoning_summary_text.delta",
    "response.reasoning_text.delta",
)


def encode(
    model: str, request: ModelRequest, messages: Sequence[Message]
) -> dict[str, Any]:
    options = request_options(request)
    if request.reasoning_effort and request.reasoning_effort != "auto":
        options.setdefault("reasoning", {"effort": request.reasoning_effort})
    options["include"] = list(
        dict.fromkeys([*(options.get("include") or ()), "reasoning.encrypted_content"])
    )
    return dict(
        model=model,
        input_data=_encode_messages(messages),
        instructions=request.system_prompt,
        tools=tools_wire(request, _encode_tool),
        tool_choice=request.tool_choice,
        max_output_tokens=request.max_tokens,
        temperature=request.temperature,
        response_format=request.response_format,
        stream=not is_structured_output_type(request.response_format),
        **options,
    )


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    result = await client.aresponses(**kwargs)
    if kwargs.get("stream", True):
        return result
    return _wrap_non_stream_response(result)


async def _wrap_non_stream_response(response: Any) -> AsyncIterator[Any]:
    emitted_text = False
    for item in getattr(response, "output", None) or ():
        yield SimpleNamespace(type="response.output_item.added", item=item)
        if getattr(item, "type", "") == "message":
            for part in getattr(item, "content", None) or ():
                if text := getattr(part, "text", ""):
                    emitted_text = True
                    yield SimpleNamespace(
                        type="response.output_text.delta", delta=str(text)
                    )
        yield SimpleNamespace(type="response.output_item.done", item=item)

    if not emitted_text and (output_text := getattr(response, "output_text", "")):
        yield SimpleNamespace(type="response.output_text.delta", delta=str(output_text))

    terminal = (
        "response.incomplete"
        if getattr(response, "status", "") == "incomplete"
        else "response.completed"
    )
    yield SimpleNamespace(type=terminal, response=response)


def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    return decode_stream(raw_stream, _ResponsesDecoder(origin))


MODE = WireMode(encode=encode, send=send, decode=decode)


def _encode_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            if parts := _encode_blocks(msg.wire_content):
                items.append({"role": "user", "content": parts})
        elif isinstance(msg, AssistantMessage):
            items.extend(_encode_assistant(msg))
        else:
            items.append(_encode_tool_result(msg))
    return items


def _encode_blocks(blocks: Sequence[ContentBlock]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, TextBlock):
            parts.append({"type": "input_text", "text": block.text})
        elif isinstance(block, ImageBlock):
            parts.append({"type": "input_image", "image_url": media_url(block)})
        elif isinstance(block, DocumentBlock):
            if block.source_type == "base64":
                parts.append(
                    {
                        "type": "input_file",
                        "filename": block.filename or "document.pdf",
                        "file_data": media_url(block),
                    }
                )
            else:
                parts.append({"type": "input_file", "file_url": block.data})
    return parts


def _encode_assistant(msg: AssistantMessage) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    reasoning_items = msg.provider_extra.get("responses_reasoning")
    if isinstance(reasoning_items, list):
        items.extend(deepcopy(r) for r in reasoning_items if isinstance(r, dict))
    if text := blocks_text(msg.content):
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
    return items


def _encode_tool_result(msg: ToolResultMessage) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": msg.tool_call_id,
        "output": (
            _encode_blocks(msg.content)
            if has_media(msg.content)
            else blocks_text(msg.content)
        ),
    }


def _encode_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": deepcopy(spec.parameters),
    }


class _ResponsesDecoder:
    def __init__(self, origin: tuple[str, ...]) -> None:
        self.origin = origin
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.reasoning_items: list[dict[str, Any]] = []
        self.server_blocks: list[ContentBlock] = []
        self.tool_calls: list[ToolCall] = []
        self.pending_calls: dict[str, PendingCall] = {}
        self.pending_search_ids: list[str] = []
        self.finish_reason = "stop"
        self.usage: Usage | None = None

    def feed(self, event: Any) -> Iterator[ModelStreamEvent]:
        event_type = getattr(event, "type", "")
        if event_type == "response.output_text.delta":
            if delta := getattr(event, "delta", ""):
                self.text_parts.append(delta)
                yield TextDeltaEvent(delta=delta)
        elif event_type in _REASONING_DELTAS:
            if delta := getattr(event, "delta", ""):
                self.thinking_parts.append(delta)
                yield ThinkingDeltaEvent(delta=delta)
        elif event_type == "response.output_item.added":
            yield from self._on_item_added(getattr(event, "item", None))
        elif event_type == "response.function_call_arguments.delta":
            call = self.pending_calls.get(str(getattr(event, "item_id", "") or ""))
            delta = str(getattr(event, "delta", "") or "")
            if call is not None and delta:
                call.args.append(delta)
                yield ToolCallGeneratingEvent(
                    tool_call_id=call.id, tool_name=call.name, arguments_delta=delta
                )
        elif event_type == "response.output_item.done":
            yield from self._on_item_done(getattr(event, "item", None))
        elif event_type in ("response.completed", "response.incomplete"):
            if event_type == "response.incomplete":
                self.finish_reason = "length"
            elif self.tool_calls:
                self.finish_reason = "tool_calls"
            if (
                raw_usage := getattr(getattr(event, "response", None), "usage", None)
            ) is not None:
                self.usage = extract_usage(raw_usage)
                yield UsageEvent(usage=self.usage)

    def finish(self) -> Iterator[ModelStreamEvent]:
        for call in self.pending_calls.values():
            if call.name:
                self.tool_calls.append(
                    ToolCall(
                        id=call.id or f"call_{len(self.tool_calls)}",
                        name=call.name,
                        arguments=call.arguments,
                    )
                )
        for call_id in self.pending_search_ids:
            yield self._record_search_result(call_id, ())

        blocks: list[ContentBlock] = []
        if self.thinking_parts:
            blocks.append(ThinkingBlock(text="".join(self.thinking_parts)))
        blocks.extend(self.server_blocks)
        if self.text_parts:
            blocks.append(TextBlock("".join(self.text_parts)))
        extra = (
            {"responses_reasoning": self.reasoning_items}
            if self.reasoning_items
            else {}
        )
        yield ModelCompletedEvent(
            message=AssistantMessage(
                content=tuple(blocks),
                tool_calls=tuple(self.tool_calls),
                usage=self.usage,
                finish_reason=self.finish_reason,
                origin=self.origin,
                provider_extra=extra,
            )
        )

    def _on_item_added(self, item: Any) -> Iterator[ModelStreamEvent]:
        item_type = getattr(item, "type", "")
        if item_type == "function_call":
            item_id = str(getattr(item, "id", "") or "")
            self.pending_calls[item_id] = PendingCall(
                id=str(getattr(item, "call_id", "") or item_id),
                name=str(getattr(item, "name", "") or ""),
            )
        elif item_type == "web_search_call":
            yield SearchStartEvent(
                call_id=str(getattr(item, "id", "") or ""),
                query=_action_query(getattr(item, "action", None)),
            )

    def _on_item_done(self, item: Any) -> Iterator[ModelStreamEvent]:
        item_type = getattr(item, "type", "")
        if item_type == "function_call":
            item_id = str(getattr(item, "id", "") or "")
            call = self.pending_calls.pop(item_id, None) or PendingCall(id=item_id)
            raw_args = getattr(item, "arguments", None)
            self.tool_calls.append(
                ToolCall(
                    id=str(getattr(item, "call_id", "") or call.id),
                    name=str(getattr(item, "name", "") or call.name),
                    arguments=(
                        parse_json_args(raw_args)
                        if isinstance(raw_args, str)
                        else call.arguments
                    ),
                )
            )
        elif item_type == "web_search_call":
            call_id = str(getattr(item, "id", "") or "")
            query = _action_query(getattr(item, "action", None))
            self.server_blocks.append(
                ServerToolUseBlock(
                    id=call_id,
                    name="web_search",
                    input={"query": query} if query else {},
                )
            )
            if sources := _search_item_sources(item):
                yield self._record_search_result(call_id, sources)
            else:
                self.pending_search_ids.append(call_id)
        elif item_type == "reasoning":
            if reasoning_dict := _reasoning_item_dict(item):
                self.reasoning_items.append(reasoning_dict)
        elif item_type == "message" and self.pending_search_ids:
            sources = _message_citations(item)
            for call_id in self.pending_search_ids:
                yield self._record_search_result(call_id, sources)
            self.pending_search_ids.clear()

    def _record_search_result(
        self, call_id: str, sources: tuple[dict[str, str], ...]
    ) -> SearchEndEvent:
        self.server_blocks.append(
            ServerToolResultBlock(
                tool_use_id=call_id, name="web_search", sources=sources
            )
        )
        return SearchEndEvent(call_id=call_id, sources=sources)


def _action_query(action: Any) -> str:
    if action is None:
        return ""
    if query := getattr(action, "query", None):
        return str(query)
    if queries := getattr(action, "queries", None):
        return ", ".join(str(q) for q in queries if q)
    return str(getattr(action, "url", None) or "")


def _search_item_sources(item: Any) -> tuple[dict[str, str], ...]:
    raw_items: list[Any] = []
    if results := getattr(item, "results", None):
        raw_items.extend(results)
    if action_sources := getattr(getattr(item, "action", None), "sources", None):
        raw_items.extend(action_sources)
    return extract_sources(raw_items)


def _message_citations(item: Any) -> tuple[dict[str, str], ...]:
    return extract_sources(
        [
            ann
            for part in getattr(item, "content", None) or ()
            for ann in getattr(part, "annotations", None) or ()
            if getattr(ann, "type", None) == "url_citation"
        ]
    )


def _reasoning_item_dict(item: Any) -> dict[str, Any] | None:
    raw = (
        item.model_dump(exclude_none=True)
        if hasattr(item, "model_dump")
        else {
            k: getattr(item, k)
            for k in ("id", "type", "summary", "encrypted_content")
            if getattr(item, k, None) is not None
        }
    )
    if not raw.get("encrypted_content") and not raw.get("summary"):
        return None
    out: dict[str, Any] = {"type": "reasoning", "summary": raw.get("summary") or []}
    if raw.get("id"):
        out["id"] = raw["id"]
    if raw.get("encrypted_content"):
        out["encrypted_content"] = raw["encrypted_content"]
    return out
