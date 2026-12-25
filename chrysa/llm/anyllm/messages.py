from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from any_llm import AnyLLM
from any_llm.utils.structured_output import normalize_output_config

from chrysa.llm.anyllm._shared import (
    WireMessages,
    WireMode,
    apply_tail_cache_control,
    decode_stream,
    extract_sources,
    media_source,
    parse_json_args,
    request_options,
    system_content,
    tools_wire,
)
from chrysa.llm.base import (
    DEFAULT_MAX_TOKENS,
    ModelCompletedEvent,
    ModelRequest,
    ModelStreamEvent,
    PromptTooLongError,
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
    ToolSpec,
    Usage,
    UserMessage,
    blocks_text,
    has_media,
)

_FINISH_REASONS = {
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
_USAGE_FIELDS = (
    ("input_tokens", "raw_input"),
    ("output_tokens", "output"),
    ("cache_read_input_tokens", "cache_read"),
    ("cache_creation_input_tokens", "cache_write"),
)


def encode(
    model: str,
    request: ModelRequest,
    messages: Sequence[Message],
    *,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    options = request_options(request)
    max_tokens = request.max_tokens or default_max_tokens
    output_format = request.response_format

    if "thinking" not in options and request.reasoning_effort is not None:
        output_format = _apply_reasoning_effort(
            request.reasoning_effort,
            output_format=output_format,
            options=options,
        )

    thinking_cfg = options.get("thinking")
    thinking_active = isinstance(thinking_cfg, Mapping) and thinking_cfg.get(
        "type"
    ) not in (None, "disabled")
    if thinking_active:
        options.pop("top_p", None)
        options.pop("top_k", None)

    return dict(
        model=model,
        messages=_encode_messages(request, messages),
        max_tokens=max_tokens,
        system=system_content(request),
        tools=tools_wire(request, _encode_tool),
        tool_choice=(
            request.tool_choice if isinstance(request.tool_choice, dict) else None
        ),
        temperature=None if thinking_active else request.temperature,
        output_format=output_format,
        stream=True,
        **options,
    )


def _apply_reasoning_effort(
    effort: str,
    *,
    output_format: dict[str, Any] | type[Any] | None,
    options: dict[str, Any],
) -> dict[str, Any] | type[Any] | None:
    if effort == "none":
        options["thinking"] = {"type": "disabled"}
        return output_format
    if not effort or effort == "auto":
        return output_format

    options["thinking"] = {"type": "adaptive"}
    if output_format is None:
        return {"effort": effort}
    if isinstance(output_format, dict):
        return {**normalize_output_config(output_format), "effort": effort}
    options["output_config"] = {
        **dict(options.get("output_config") or {}),
        "effort": effort,
    }
    return output_format


async def send(client: AnyLLM, kwargs: dict[str, Any]) -> AsyncIterator[Any]:
    return await client.amessages(**kwargs)


def decode(
    raw_stream: AsyncIterator[Any], origin: tuple[str, ...]
) -> AsyncIterator[ModelStreamEvent]:
    return decode_stream(raw_stream, _MessagesDecoder(origin))


MODE = WireMode(encode=encode, send=send, decode=decode)


def _encode_messages(
    request: ModelRequest, messages: Sequence[Message]
) -> WireMessages:
    wire: WireMessages = []
    for msg in messages:
        if isinstance(msg, AssistantMessage):
            if parts := _encode_assistant(msg):
                wire.append({"role": "assistant", "content": parts})
            continue
        parts = (
            [
                _encode_block(b)
                for b in msg.wire_content
                if isinstance(b, TextBlock | ImageBlock | DocumentBlock)
            ]
            if isinstance(msg, UserMessage)
            else [_encode_tool_result(msg)]
        )
        if not parts:
            continue
        if wire and wire[-1]["role"] == "user":
            wire[-1]["content"].extend(parts)
        else:
            wire.append({"role": "user", "content": parts})
    apply_tail_cache_control(wire, request.cache_control)
    return wire


def _encode_block(block: TextBlock | ImageBlock | DocumentBlock) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    kind = "image" if isinstance(block, ImageBlock) else "document"
    return {"type": kind, "source": media_source(block)}


def _encode_assistant(msg: AssistantMessage) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for block in msg.content:
        if isinstance(block, ThinkingBlock):
            if block.redacted_data:
                parts.append({"type": "redacted_thinking", "data": block.redacted_data})
            elif block.signature:
                parts.append(
                    {
                        "type": "thinking",
                        "thinking": block.text,
                        "signature": block.signature,
                    }
                )
        elif isinstance(block, TextBlock):
            parts.append(_encode_block(block))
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


def _encode_tool_result(msg: ToolResultMessage) -> dict[str, Any]:
    content: str | list[dict[str, Any]] = (
        [
            _encode_block(b)
            for b in msg.content
            if isinstance(b, TextBlock | ImageBlock | DocumentBlock)
        ]
        if has_media(msg.content)
        else blocks_text(msg.content)
    )
    return {
        "type": "tool_result",
        "tool_use_id": msg.tool_call_id,
        "content": content,
        "is_error": msg.is_error,
    }


def _encode_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": deepcopy(spec.parameters),
    }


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
        for raw_key, attr in _USAGE_FIELDS:
            if (val := getattr(raw, raw_key, None)) is not None:
                setattr(self, attr, int(val))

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
    json_parts: list[str] = field(default_factory=list)
    initial_input: dict[str, Any] = field(default_factory=dict)
    sources: tuple[dict[str, str], ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> _OpenBlock:
        block_type = getattr(raw, "type", "")
        raw_input = getattr(raw, "input", None)
        block_id = (
            getattr(raw, "tool_use_id", "")
            if block_type == "web_search_tool_result"
            else getattr(raw, "id", "") or ""
        )
        return cls(
            type=block_type,
            id=str(block_id),
            name=str(getattr(raw, "name", "") or ""),
            signature=str(getattr(raw, "signature", "") or ""),
            data=str(getattr(raw, "data", "") or ""),
            initial_input=dict(raw_input) if isinstance(raw_input, dict) else {},
            sources=(
                extract_sources(getattr(raw, "content", None))
                if block_type == "web_search_tool_result"
                else ()
            ),
        )

    def close(self) -> ContentBlock | ToolCall | None:
        if self.type == "text":
            body = "".join(self.text)
            return TextBlock(body) if body else None
        if self.type == "thinking":
            return ThinkingBlock(text="".join(self.text), signature=self.signature)
        if self.type == "redacted_thinking":
            return ThinkingBlock(redacted_data=self.data)
        if self.type == "tool_use":
            return ToolCall(
                id=self.id,
                name=self.name,
                arguments=parse_json_args("".join(self.json_parts)),
            )
        if self.type == "server_tool_use":
            parsed = (
                parse_json_args("".join(self.json_parts))
                if self.json_parts
                else self.initial_input
            )
            return ServerToolUseBlock(id=self.id, name=self.name, input=parsed)
        if self.type == "web_search_tool_result":
            return ServerToolResultBlock(
                tool_use_id=self.id, name="web_search", sources=self.sources
            )
        return None


class _MessagesDecoder:
    def __init__(self, origin: tuple[str, ...]) -> None:
        self.origin = origin
        self.blocks: list[ContentBlock] = []
        self.tool_calls: list[ToolCall] = []
        self.open_blocks: dict[int, _OpenBlock] = {}
        self.finish_reason = "stop"
        self.usage_acc = _AnthropicUsage()
        self.usage: Usage | None = None

    def feed(self, event: Any) -> Iterator[ModelStreamEvent]:
        event_type = getattr(event, "type", "")
        if event_type == "message_start":
            self.usage_acc.update(
                getattr(getattr(event, "message", None), "usage", None)
            )
        elif event_type == "content_block_start":
            block = _OpenBlock.from_raw(getattr(event, "content_block", None))
            self.open_blocks[int(getattr(event, "index", 0))] = block
            if block.type == "server_tool_use" and block.name == "web_search":
                yield SearchStartEvent(
                    call_id=block.id, query=str(block.initial_input.get("query", ""))
                )
        elif event_type == "content_block_delta":
            yield from self._on_block_delta(event)
        elif event_type == "content_block_stop":
            yield from self._on_block_stop(event)
        elif event_type == "message_delta":
            if stop_reason := getattr(
                getattr(event, "delta", None), "stop_reason", None
            ):
                if stop_reason == "model_context_window_exceeded":
                    raise PromptTooLongError(
                        "Anthropic response stopped with model_context_window_exceeded",
                        code="context_length_exceeded",
                    )
                self.finish_reason = _FINISH_REASONS.get(stop_reason, "stop")
            if (raw_usage := getattr(event, "usage", None)) is not None:
                self.usage_acc.update(raw_usage)
                self.usage = self.usage_acc.to_usage()
                yield UsageEvent(usage=self.usage)
        elif event_type == "message_stop" and not self.usage_acc.seen:
            self.usage_acc.update(
                getattr(getattr(event, "message", None), "usage", None)
            )

    def finish(self) -> Iterator[ModelStreamEvent]:
        if self.usage_acc.seen and self.usage is None:
            self.usage = self.usage_acc.to_usage()
            yield UsageEvent(usage=self.usage)
        yield ModelCompletedEvent(
            message=AssistantMessage(
                content=tuple(self.blocks),
                tool_calls=tuple(self.tool_calls),
                usage=self.usage,
                finish_reason=self.finish_reason,
                origin=self.origin,
            )
        )

    def _on_block_delta(self, event: Any) -> Iterator[ModelStreamEvent]:
        block = self.open_blocks.get(int(getattr(event, "index", 0))) or _OpenBlock()
        delta = getattr(event, "delta", None)
        delta_type = getattr(delta, "type", "")
        if delta_type == "text_delta" and (
            piece := str(getattr(delta, "text", "") or "")
        ):
            block.text.append(piece)
            yield TextDeltaEvent(delta=piece)
        elif delta_type == "thinking_delta" and (
            piece := str(getattr(delta, "thinking", "") or "")
        ):
            block.text.append(piece)
            yield ThinkingDeltaEvent(delta=piece)
        elif delta_type == "signature_delta":
            block.signature += str(getattr(delta, "signature", "") or "")
        elif delta_type == "input_json_delta" and (
            piece := str(getattr(delta, "partial_json", "") or "")
        ):
            block.json_parts.append(piece)
            if block.type == "tool_use":
                yield ToolCallGeneratingEvent(
                    tool_call_id=block.id, tool_name=block.name, arguments_delta=piece
                )

    def _on_block_stop(self, event: Any) -> Iterator[ModelStreamEvent]:
        opened = self.open_blocks.pop(int(getattr(event, "index", 0)), None)
        closed = opened.close() if opened is not None else None
        if isinstance(closed, ToolCall):
            self.tool_calls.append(closed)
        elif isinstance(closed, ServerToolResultBlock):
            self.blocks.append(closed)
            yield SearchEndEvent(call_id=closed.tool_use_id, sources=closed.sources)
        elif closed is not None:
            self.blocks.append(closed)
