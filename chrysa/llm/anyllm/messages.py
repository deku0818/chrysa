from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from any_llm import AnyLLM

from chrysa.llm.anyllm._shared import (
    WireMessages,
    WireMode,
    apply_tail_cache_control,
    extract_sources,
    media_source,
    parse_json_args,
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
    Usage,
    UserMessage,
)

_DEFAULT_MAX_TOKENS = 8192
_FINISH_REASONS = {"max_tokens": "length", "tool_use": "tool_calls"}


def _part(block: TextBlock | ImageBlock | DocumentBlock) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    kind = "image" if isinstance(block, ImageBlock) else "document"
    return {"type": kind, "source": media_source(block)}


def _assistant_parts(msg: AssistantMessage) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for b in msg.content:
        if isinstance(b, ThinkingBlock):
            if b.redacted_data:
                parts.append({"type": "redacted_thinking", "data": b.redacted_data})
            elif b.signature:
                parts.append(
                    {"type": "thinking", "thinking": b.text, "signature": b.signature}
                )
        elif isinstance(b, TextBlock):
            parts.append(_part(b))
    parts.extend(
        {
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": deepcopy(tc.arguments),
        }
        for tc in msg.tool_calls
    )
    return parts


def _tool_result(msg: ToolResultMessage) -> dict[str, Any]:
    content: str | list[dict[str, Any]]
    if any(isinstance(b, ImageBlock | DocumentBlock) for b in msg.content):
        content = [
            _part(b)
            for b in msg.content
            if isinstance(b, TextBlock | ImageBlock | DocumentBlock)
        ]
    else:
        content = "".join(b.text for b in msg.content if isinstance(b, TextBlock))
    return {
        "type": "tool_result",
        "tool_use_id": msg.tool_call_id,
        "content": content,
        "is_error": msg.is_error,
    }


def _is_tool_result_turn(entry: dict[str, Any]) -> bool:
    content = entry["content"]
    return (
        entry["role"] == "user"
        and isinstance(content, list)
        and bool(content)
        and content[0].get("type") == "tool_result"
    )


def _messages(request: ModelRequest, messages: Sequence[Message]) -> WireMessages:
    wire: WireMessages = []
    for msg in messages:
        if isinstance(msg, UserMessage):
            parts = [
                _part(b)
                for b in msg.wire_content
                if isinstance(b, TextBlock | ImageBlock | DocumentBlock)
            ]
            if parts:
                wire.append({"role": "user", "content": parts})
        elif isinstance(msg, AssistantMessage):
            parts = _assistant_parts(msg)
            if parts:
                wire.append({"role": "assistant", "content": parts})
        elif wire and _is_tool_result_turn(wire[-1]):
            wire[-1]["content"].append(_tool_result(msg))
        else:
            wire.append({"role": "user", "content": [_tool_result(msg)]})
    apply_tail_cache_control(wire, request.cache_control)
    return wire


def _tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": deepcopy(spec.parameters),
    }


def encode(
    model: str, request: ModelRequest, messages: Sequence[Message]
) -> dict[str, Any]:
    return dict(
        model=model,
        messages=_messages(request, messages),
        max_tokens=request.max_tokens or _DEFAULT_MAX_TOKENS,
        system=system_content(request),
        tools=tools_wire(request, _tool),
        tool_choice=(
            request.tool_choice if isinstance(request.tool_choice, dict) else None
        ),
        temperature=request.temperature,
        output_format=request.response_format,
        stream=True,
        **request_options(request),
    )


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    return await client.amessages(**kwargs)


@dataclass
class _AnthropicUsage:
    raw_input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    seen: bool = False

    def update(self, raw: Any) -> None:
        if raw is None:
            return
        self.seen = True
        if (v := getattr(raw, "input_tokens", None)) is not None:
            self.raw_input = int(v)
        if (v := getattr(raw, "output_tokens", None)) is not None:
            self.output = int(v)
        if (v := getattr(raw, "cache_read_input_tokens", None)) is not None:
            self.cache_read = int(v)
        if (v := getattr(raw, "cache_creation_input_tokens", None)) is not None:
            self.cache_write = int(v)

    def to_usage(self) -> Usage:
        # Anthropic reports cache read/write tokens separately from input_tokens;
        # fold them into input_tokens so Usage.window_tokens reflects the full prompt.
        total_input = self.raw_input + self.cache_read + self.cache_write
        return Usage(
            input_tokens=total_input,
            output_tokens=self.output,
            cache_read_tokens=self.cache_read,
            cache_write_tokens=self.cache_write,
            total_tokens=total_input + self.output,
        )


@dataclass
class _OpenBlock:
    type: str = ""
    id: str = ""
    name: str = ""
    text: list[str] = field(default_factory=list)
    signature: str = ""
    data: str = ""
    json: list[str] = field(default_factory=list)
    initial_input: dict[str, Any] = field(default_factory=dict)
    sources: tuple[dict[str, str], ...] = ()

    def close(self) -> ContentBlock | ToolCall | None:
        if self.type == "text":
            text = "".join(self.text)
            return TextBlock(text) if text else None
        if self.type == "thinking":
            return ThinkingBlock(text="".join(self.text), signature=self.signature)
        if self.type == "redacted_thinking":
            return ThinkingBlock(redacted_data=self.data)
        if self.type == "tool_use":
            return ToolCall(
                id=self.id,
                name=self.name,
                arguments=parse_json_args("".join(self.json)),
            )
        if self.type == "server_tool_use":
            parsed = (
                parse_json_args("".join(self.json)) if self.json else self.initial_input
            )
            return ServerToolUseBlock(id=self.id, name=self.name, input=parsed)
        if self.type == "web_search_tool_result":
            return ServerToolResultBlock(
                tool_use_id=self.id, name="web_search", sources=self.sources
            )
        return None


async def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    blocks: list[ContentBlock] = []
    tool_calls: list[ToolCall] = []
    open_blocks: dict[int, _OpenBlock] = {}
    finish_reason = "stop"
    acc = _AnthropicUsage()
    usage: Usage | None = None

    async for ev in raw_stream:
        etype = getattr(ev, "type", "")
        if etype == "message_start":
            acc.update(getattr(getattr(ev, "message", None), "usage", None))
        elif etype == "content_block_start":
            cb = getattr(ev, "content_block", None)
            btype = getattr(cb, "type", "")
            inp = getattr(cb, "input", None)
            block = _OpenBlock(
                type=btype,
                id=str(
                    getattr(cb, "tool_use_id", "")
                    if btype == "web_search_tool_result"
                    else getattr(cb, "id", "") or ""
                ),
                name=str(getattr(cb, "name", "") or ""),
                signature=str(getattr(cb, "signature", "") or ""),
                data=str(getattr(cb, "data", "") or ""),
                initial_input=dict(inp) if isinstance(inp, dict) else {},
                sources=(
                    extract_sources(getattr(cb, "content", None))
                    if btype == "web_search_tool_result"
                    else ()
                ),
            )
            open_blocks[int(getattr(ev, "index", 0))] = block
            if block.type == "server_tool_use" and block.name == "web_search":
                q = block.initial_input.get("query", "")
                yield SearchStartEvent(call_id=block.id, query=str(q))
        elif etype == "content_block_delta":
            block = open_blocks.get(int(getattr(ev, "index", 0))) or _OpenBlock()
            delta = getattr(ev, "delta", None)
            dtype = getattr(delta, "type", "")
            if dtype == "text_delta":
                piece = str(getattr(delta, "text", "") or "")
                if piece:
                    block.text.append(piece)
                    yield TextDeltaEvent(delta=piece)
            elif dtype == "thinking_delta":
                piece = str(getattr(delta, "thinking", "") or "")
                if piece:
                    block.text.append(piece)
                    yield ThinkingDeltaEvent(delta=piece)
            elif dtype == "signature_delta":
                block.signature += str(getattr(delta, "signature", "") or "")
            elif dtype == "input_json_delta":
                piece = str(getattr(delta, "partial_json", "") or "")
                if piece:
                    block.json.append(piece)
                    if block.type == "tool_use":
                        yield ToolCallGeneratingEvent(
                            tool_call_id=block.id,
                            tool_name=block.name,
                            arguments_delta=piece,
                        )
        elif etype == "content_block_stop":
            opened = open_blocks.pop(int(getattr(ev, "index", 0)), None)
            closed = opened.close() if opened is not None else None
            if isinstance(closed, ToolCall):
                tool_calls.append(closed)
            elif isinstance(closed, ServerToolResultBlock):
                blocks.append(closed)
                yield SearchEndEvent(call_id=closed.tool_use_id, sources=closed.sources)
            elif closed is not None:
                blocks.append(closed)
        elif etype == "message_delta":
            stop_reason = getattr(getattr(ev, "delta", None), "stop_reason", None)
            if stop_reason:
                finish_reason = _FINISH_REASONS.get(stop_reason, "stop")
            raw_usage = getattr(ev, "usage", None)
            if raw_usage is not None:
                acc.update(raw_usage)
                usage = acc.to_usage()
                yield UsageEvent(usage=usage)
        elif etype == "message_stop":
            if not acc.seen:
                acc.update(getattr(getattr(ev, "message", None), "usage", None))

    if acc.seen and usage is None:
        usage = acc.to_usage()
        yield UsageEvent(usage=usage)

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
