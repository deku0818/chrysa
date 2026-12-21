from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from any_llm import AnyLLM
from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError as AnyLLMAuthError,
    ContextLengthExceededError,
    RateLimitError as AnyLLMRateLimitError,
)

from chrysa.llm.base import (
    AuthenticationError,
    ModelError,
    ModelRequest,
    ModelStreamEvent,
    PromptTooLongError,
    RateLimitError,
    ToolSpec,
    TransientModelError,
)
from chrysa.types.messages import DocumentBlock, ImageBlock, Message, Usage

WireMessages = list[dict[str, Any]]


@dataclass(frozen=True)
class WireMode:
    encode: Callable[[str, ModelRequest, Sequence[Message]], dict[str, Any]]
    send: Callable[[AnyLLM, dict[str, Any]], Awaitable[AsyncIterator[Any]]]
    decode: Callable[
        [AsyncIterator[Any], tuple[str, ...]], AsyncIterator[ModelStreamEvent]
    ]


@dataclass
class PendingCall:
    id: str = ""
    name: str = ""
    args: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def arguments(self) -> dict[str, Any]:
        return parse_json_args("".join(self.args))


_TRANSIENT_EXC_NAMES = frozenset(
    {
        "RemoteProtocolError",
        "ConnectError",
        "ReadError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteError",
    }
)


def _is_transient_transport(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (ConnectionError, TimeoutError)):
            return True
        if type(cur).__name__ in _TRANSIENT_EXC_NAMES:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def translate_exception(exc: Exception) -> ModelError:
    if isinstance(exc, ContextLengthExceededError):
        return PromptTooLongError(str(exc), code="context_length_exceeded")
    if isinstance(exc, AnyLLMRateLimitError):
        return RateLimitError(str(exc), code="rate_limit")
    if isinstance(exc, AnyLLMAuthError):
        return AuthenticationError(str(exc), code="authentication")
    if _is_transient_transport(exc):
        return TransientModelError(str(exc), code=type(exc).__name__)
    if isinstance(exc, AnyLLMError):
        msg = str(exc)
        low = msg.lower()
        if (
            "prompt is too long" in low
            or "context length" in low
            or "maximum context" in low
        ):
            return PromptTooLongError(msg, code="context_length_exceeded")
        return ModelError(msg, code=type(exc).__name__)
    return ModelError(str(exc), code=type(exc).__name__)


def extract_usage(raw_usage: Any) -> Usage:
    prompt = getattr(raw_usage, "prompt_tokens", None)
    if prompt is None:
        prompt = getattr(raw_usage, "input_tokens", 0) or 0
    completion = getattr(raw_usage, "completion_tokens", None)
    if completion is None:
        completion = getattr(raw_usage, "output_tokens", 0) or 0
    total = getattr(raw_usage, "total_tokens", None)
    p_details = getattr(raw_usage, "prompt_tokens_details", None) or getattr(
        raw_usage, "input_tokens_details", None
    )
    c_details = getattr(raw_usage, "completion_tokens_details", None) or getattr(
        raw_usage, "output_tokens_details", None
    )
    cache_read = (
        getattr(p_details, "cached_tokens", None)
        or getattr(raw_usage, "cache_read_input_tokens", None)
        or 0
    )
    cache_write = (
        getattr(p_details, "cache_write_tokens", None)
        or getattr(raw_usage, "cache_creation_input_tokens", None)
        or 0
    )
    reasoning = getattr(c_details, "reasoning_tokens", None) or 0
    return Usage(
        input_tokens=int(prompt),
        output_tokens=int(completion),
        cache_read_tokens=int(cache_read),
        cache_write_tokens=int(cache_write),
        reasoning_tokens=int(reasoning),
        total_tokens=int(total) if total is not None else None,
    )


def parse_json_args(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


def dump_json_args(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, ensure_ascii=False)


def merge_extra(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    for k, v in incoming.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            merge_extra(target[k], v)
        elif isinstance(v, list) and isinstance(target.get(k), list):
            target[k].extend(deepcopy(v))
        else:
            target[k] = deepcopy(v)


def _media_type(block: ImageBlock | DocumentBlock) -> str:
    if block.media_type:
        return block.media_type
    return "image/png" if isinstance(block, ImageBlock) else "application/pdf"


def media_url(block: ImageBlock | DocumentBlock) -> str:
    if block.source_type == "base64":
        return f"data:{_media_type(block)};base64,{block.data}"
    return block.data


def media_source(block: ImageBlock | DocumentBlock) -> dict[str, Any]:
    if block.source_type == "base64":
        return {"type": "base64", "media_type": _media_type(block), "data": block.data}
    return {"type": "url", "url": block.data}


def system_content(request: ModelRequest) -> str | list[dict[str, Any]] | None:
    if request.system_prompt and request.cache_control:
        return [
            {
                "type": "text",
                "text": request.system_prompt,
                "cache_control": deepcopy(request.cache_control),
            }
        ]
    return request.system_prompt


def apply_tail_cache_control(
    wire_messages: WireMessages, cache_control: dict[str, Any] | None
) -> None:
    if not cache_control:
        return
    cc = deepcopy(cache_control)
    for msg in reversed(wire_messages):
        if msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            msg["content"] = [{"type": "text", "text": content, "cache_control": cc}]
            return
        if isinstance(content, list) and content:
            for block in reversed(content):
                if isinstance(block, dict) and block.get("type") not in (
                    "thinking",
                    "redacted_thinking",
                ):
                    block["cache_control"] = cc
                    return


def tools_wire(
    request: ModelRequest, encode: Callable[[ToolSpec], dict[str, Any]]
) -> list[dict[str, Any]] | None:
    out = [encode(t) for t in request.tools]
    out.extend(deepcopy(bt) for bt in request.builtin_tools)
    return out or None


def extract_sources(items: Any) -> tuple[dict[str, str], ...]:
    if not items or isinstance(items, (str, bytes, dict)):
        return ()
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for item in items:
        url = item.get("url") if isinstance(item, dict) else getattr(item, "url", None)
        if not url:
            continue
        url_str = str(url).strip()
        if not url_str or url_str in seen:
            continue
        seen.add(url_str)
        title = (
            item.get("title")
            if isinstance(item, dict)
            else getattr(item, "title", None)
        )
        sources.append({"title": str(title or ""), "url": url_str})
    return tuple(sources)


def request_options(request: ModelRequest) -> dict[str, Any]:
    options = dict(request.provider_options)
    if request.extra_body:
        options["extra_body"] = deepcopy(request.extra_body)
    if request.extra_headers:
        options["extra_headers"] = dict(request.extra_headers)
    return options
