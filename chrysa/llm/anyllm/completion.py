from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    PendingCall,
    WireMessages,
    WireMode,
    apply_tail_cache_control,
    decode_stream,
    dump_json_args,
    extract_sources,
    extract_usage,
    media_url,
    merge_extra,
    request_options,
    system_content,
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
    thinking_content,
)

ReasoningField = Literal["reasoning", "reasoning_content"]

_DETAIL_TEXT_FIELDS = {
    "reasoning.text": "text",
    "reasoning.summary": "summary",
    "summary": "summary",
}
_DETAIL_IDENTITY = ("id", "index", "format", "signature")


@dataclass(frozen=True)
class CompletionDialect:
    reasoning_field: ReasoningField = "reasoning"
    require_reasoning_content: bool = False
    native_tool_media: bool = False


DEFAULT_DIALECT = CompletionDialect()


def encode(
    model: str,
    request: ModelRequest,
    messages: Sequence[Message],
    *,
    dialect: CompletionDialect = DEFAULT_DIALECT,
    default_include_thoughts: bool = False,
) -> dict[str, Any]:
    options = request_options(request)
    if request.reasoning_effort is not None:
        options["reasoning_effort"] = request.reasoning_effort
    elif default_include_thoughts and "thinking_config" not in options:
        options["thinking_config"] = {"include_thoughts": True}
    return dict(
        model=model,
        messages=_encode_messages(request, messages, dialect),
        tools=tools_wire(request, _encode_tool),
        tool_choice=request.tool_choice,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        response_format=request.response_format,
        stream=True,
        **options,
    )


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    return await client.acompletion(**kwargs)


def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    return decode_stream(raw_stream, _CompletionDecoder(origin))


MODE = WireMode(encode=encode, send=send, decode=decode)


def _encode_messages(
    request: ModelRequest, messages: Sequence[Message], dialect: CompletionDialect
) -> WireMessages:
    system = system_content(request)
    wire: WireMessages = [{"role": "system", "content": system}] if system else []
    pending_attachments: list[ContentBlock] = []

    for msg in messages:
        if not isinstance(msg, ToolResultMessage) and pending_attachments:
            wire.append(
                {"role": "user", "content": _encode_blocks(pending_attachments)}
            )
            pending_attachments = []

        if isinstance(msg, ToolResultMessage) and _should_relocate_tool_media(
            msg, dialect
        ):
            wire.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": blocks_text(msg.content) or "(see attached media)",
                }
            )
            pending_attachments.extend(_tool_media_attachment_blocks(msg))
            continue

        if (entry := _encode_message(msg, dialect)) is not None:
            wire.append(entry)

    if pending_attachments:
        wire.append({"role": "user", "content": _encode_blocks(pending_attachments)})

    apply_tail_cache_control(wire, request.cache_control)
    return wire


def _should_relocate_tool_media(
    msg: ToolResultMessage, dialect: CompletionDialect
) -> bool:
    if not has_media(msg.content):
        return False
    return not dialect.native_tool_media or any(
        isinstance(b, ImageBlock | DocumentBlock) and b.source_type != "base64"
        for b in msg.content
    )


def _tool_media_attachment_blocks(msg: ToolResultMessage) -> list[ContentBlock]:
    label = (
        f"{msg.tool_name} ({msg.tool_call_id})" if msg.tool_name else msg.tool_call_id
    )
    return [
        TextBlock(f"[Media returned by tool {label}]"),
        *(
            b
            for b in msg.content
            if isinstance(b, TextBlock | ImageBlock | DocumentBlock)
        ),
    ]


def _encode_message(msg: Message, dialect: CompletionDialect) -> dict[str, Any] | None:
    if isinstance(msg, UserMessage):
        return {"role": "user", "content": _encode_blocks(msg.wire_content)}
    if isinstance(msg, AssistantMessage):
        return _encode_assistant(msg, dialect)
    return _encode_tool_result(msg)


def _encode_blocks(blocks: Sequence[ContentBlock]) -> str | list[dict[str, Any]]:
    if len(blocks) == 1 and isinstance(blocks[0], TextBlock):
        return blocks[0].text
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, TextBlock):
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            parts.append({"type": "image_url", "image_url": {"url": media_url(block)}})
        elif isinstance(block, DocumentBlock):
            entry: dict[str, Any] = {"file_data": media_url(block)}
            if block.filename:
                entry["filename"] = block.filename
            parts.append({"type": "file", "file": entry})
    return parts or ""


def _encode_assistant(
    msg: AssistantMessage, dialect: CompletionDialect
) -> dict[str, Any] | None:
    text = blocks_text(msg.content)
    extra = deepcopy(msg.provider_extra)
    details = extra.pop("reasoning_details", None)
    has_details = isinstance(details, list) and bool(details)
    reasoning_text = thinking_content(msg)
    needs_placeholder = (
        not reasoning_text
        and dialect.require_reasoning_content
        and bool(msg.tool_calls)
        and not has_details
    )
    if not (text or msg.tool_calls or has_details or reasoning_text):
        return None

    entry: dict[str, Any] = {"role": "assistant", "content": text or None}
    if has_details:
        entry["reasoning_details"] = details
    if reasoning_text:
        entry[dialect.reasoning_field] = reasoning_text
    elif needs_placeholder:
        entry["reasoning_content"] = " "

    if sig := next(
        (
            b.signature
            for b in msg.content
            if isinstance(b, ThinkingBlock) and b.signature
        ),
        "",
    ):
        extra.setdefault("anthropic", {})["signature"] = sig
    if extra:
        entry["extra_content"] = extra
    if msg.tool_calls:
        entry["tool_calls"] = [_encode_tool_call(tc) for tc in msg.tool_calls]
    return entry


def _encode_tool_call(call: ToolCall) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": dump_json_args(call.arguments)},
    }
    if call.extra:
        entry["extra_content"] = deepcopy(call.extra)
    return entry


def _encode_tool_result(msg: ToolResultMessage) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": msg.tool_call_id,
        "content": _encode_blocks(msg.content),
    }


def _encode_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": deepcopy(spec.parameters),
        },
    }


class _CompletionDecoder:
    def __init__(self, origin: tuple[str, ...]) -> None:
        self.origin = origin
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.detail_items: list[dict[str, Any]] = []
        self.pending_calls: dict[int, PendingCall] = {}
        self.id_to_idx: dict[str, int] = {}
        self.provider_extra: dict[str, Any] = {}
        self.server_blocks: list[ContentBlock] = []
        self.annotations: list[Any] = []
        self.web_search_requests = 0
        self.finish_reason = ""
        self.usage: Usage | None = None

    def feed(self, chunk: Any) -> Iterator[ModelStreamEvent]:
        if (raw_usage := getattr(chunk, "usage", None)) is not None:
            self.usage = extract_usage(raw_usage)
            stu = getattr(raw_usage, "server_tool_use", None)
            if reqs := int(getattr(stu, "web_search_requests", None) or 0):
                self.web_search_requests = max(self.web_search_requests, reqs)
            yield UsageEvent(usage=self.usage)
        choices = getattr(chunk, "choices", None) or ()
        if not choices:
            return
        choice = choices[0]
        if getattr(choice, "finish_reason", None):
            self.finish_reason = str(choice.finish_reason)
        if (delta := getattr(choice, "delta", None)) is not None:
            yield from self._feed_delta(delta)

    def finish(self) -> Iterator[ModelStreamEvent]:
        if not self.server_blocks and (
            self.annotations or self.web_search_requests > 0
        ):
            sources = extract_sources(self.annotations)
            call_id = "gemini_web_search"
            yield SearchStartEvent(call_id=call_id, query="")
            yield SearchEndEvent(call_id=call_id, sources=sources)
            self.server_blocks.extend(
                (
                    ServerToolUseBlock(id=call_id, name="web_search", input={}),
                    ServerToolResultBlock(
                        tool_use_id=call_id, name="web_search", sources=sources
                    ),
                )
            )
        if self.detail_items:
            self.provider_extra["reasoning_details"] = _merge_reasoning_details(
                self.detail_items
            )
        blocks: list[ContentBlock] = []
        anthropic_extra = self.provider_extra.get("anthropic")
        sig = (
            str(anthropic_extra.get("signature") or "")
            if isinstance(anthropic_extra, dict)
            else ""
        )
        if self.thinking_parts or sig:
            blocks.append(
                ThinkingBlock(text="".join(self.thinking_parts), signature=sig)
            )
        blocks.extend(self.server_blocks)
        if self.text_parts:
            blocks.append(TextBlock("".join(self.text_parts)))

        tool_calls = tuple(
            ToolCall(
                id=c.id or f"call_{i}",
                name=c.name,
                arguments=c.arguments,
                extra=c.extra,
            )
            for i, c in sorted(self.pending_calls.items())
            if c.name
        )
        yield ModelCompletedEvent(
            message=AssistantMessage(
                content=tuple(blocks),
                tool_calls=tool_calls,
                usage=self.usage,
                finish_reason=self.finish_reason,
                origin=self.origin,
                provider_extra=self.provider_extra,
            )
        )

    def _feed_delta(self, delta: Any) -> Iterator[ModelStreamEvent]:
        reasoning_text = getattr(getattr(delta, "reasoning", None), "content", None)
        if reasoning_text:
            self.thinking_parts.append(reasoning_text)
            yield ThinkingDeltaEvent(delta=reasoning_text)

        raw_details = getattr(delta, "reasoning_details", None)
        if isinstance(raw_details, list) and (
            dicts := [item for item in raw_details if isinstance(item, dict)]
        ):
            self.detail_items.extend(dicts)
            if not reasoning_text and (detail_text := _detail_thinking_text(dicts)):
                self.thinking_parts.append(detail_text)
                yield ThinkingDeltaEvent(delta=detail_text)

        if content := getattr(delta, "content", None):
            self.text_parts.append(content)
            yield TextDeltaEvent(delta=content)

        if annotations := getattr(delta, "annotations", None):
            self.annotations.extend(annotations)

        delta_extra = getattr(delta, "extra_content", None)
        if isinstance(delta_extra, dict) and delta_extra:
            merge_extra(self.provider_extra, delta_extra)
            blocks, events = _extract_server_blocks(delta_extra)
            self.server_blocks.extend(blocks)
            yield from events

        for call_delta in getattr(delta, "tool_calls", None) or ():
            yield from self._feed_tool_call(call_delta)

    def _feed_tool_call(self, call_delta: Any) -> Iterator[ModelStreamEvent]:
        raw_idx = getattr(call_delta, "index", None)
        raw_id = str(getattr(call_delta, "id", "") or "")
        if raw_idx is not None:
            idx = int(raw_idx)
        elif raw_id:
            idx = self.id_to_idx.get(raw_id, max(self.pending_calls, default=-1) + 1)
        else:
            idx = max(self.pending_calls, default=0)

        call = self.pending_calls.setdefault(idx, PendingCall())
        if raw_id:
            call.id = raw_id
            self.id_to_idx[raw_id] = idx
        if (fn := getattr(call_delta, "function", None)) is not None:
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
        call_extra = getattr(call_delta, "extra_content", None)
        if isinstance(call_extra, dict) and call_extra:
            merge_extra(call.extra, call_extra)


def _extract_server_blocks(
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
        if item.get("type") == "server_tool_use":
            blocks.append(
                ServerToolUseBlock(
                    id=str(item.get("id", "")),
                    name=str(item.get("name", "")),
                    input=dict(item.get("input") or {}),
                )
            )
        elif item.get("type") == "web_search_tool_result":
            sources = extract_sources(item.get("content"))
            tid = str(item.get("tool_use_id", ""))
            blocks.append(
                ServerToolResultBlock(
                    tool_use_id=tid, name="web_search", sources=sources, raw=dict(item)
                )
            )
            events.append(SearchEndEvent(call_id=tid, sources=sources))
    return blocks, events


def _detail_thinking_text(items: Sequence[dict[str, Any]]) -> str:
    return "".join(
        str(piece)
        for item in items
        if (field_name := _DETAIL_TEXT_FIELDS.get(str(item.get("type") or "")))
        and (piece := item.get(field_name))
    )


def _merge_reasoning_details(
    items: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for item in items:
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
