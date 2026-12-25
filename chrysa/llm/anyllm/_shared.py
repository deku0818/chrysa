from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, TypeAlias

import httpx
from any_llm import AnyLLM
from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError as AnyLLMAuthError,
    ContextLengthExceededError,
    GatewayTimeoutError,
    InsufficientFundsError,
    MissingApiKeyError,
    RateLimitError as AnyLLMRateLimitError,
    UpstreamProviderError,
)

from chrysa.llm.base import (
    AuthenticationError,
    ModelError,
    ModelRequest,
    ModelStreamEvent,
    PromptTooLongError,
    RateLimitError,
    TransientModelError,
)
from chrysa.types.messages import DocumentBlock, ImageBlock, Message, ToolSpec, Usage

WireMessages: TypeAlias = list[dict[str, Any]]


@dataclass(frozen=True)
class WireMode:
    encode: Callable[[str, ModelRequest, Sequence[Message]], dict[str, Any]]
    send: Callable[[AnyLLM, dict[str, Any]], Awaitable[AsyncIterator[Any]]]
    decode: Callable[
        [AsyncIterator[Any], tuple[str, ...]], AsyncIterator[ModelStreamEvent]
    ]


class StreamDecoder(Protocol):
    def feed(self, item: Any) -> Iterator[ModelStreamEvent]: ...

    def finish(self) -> Iterator[ModelStreamEvent]: ...


async def decode_stream(
    raw_stream: AsyncIterator[Any], decoder: StreamDecoder
) -> AsyncIterator[ModelStreamEvent]:
    async for raw_item in raw_stream:
        for event in decoder.feed(raw_item):
            yield event
    for event in decoder.finish():
        yield event


@dataclass
class PendingCall:
    id: str = ""
    name: str = ""
    args: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def arguments(self) -> dict[str, Any]:
        return parse_json_args("".join(self.args))


def translate_exception(exc: Exception) -> ModelError:
    status = getattr(exc, "status_code", None)
    msg = str(exc)
    if isinstance(exc, InsufficientFundsError) or status == 402:
        return ModelError(msg, code="insufficient_funds")
    if isinstance(exc, ContextLengthExceededError):
        return PromptTooLongError(msg, code="context_length_exceeded")
    if isinstance(exc, (AnyLLMAuthError, MissingApiKeyError)) or status in (401, 403):
        return AuthenticationError(msg, code="authentication")
    if isinstance(exc, AnyLLMRateLimitError) or status == 429:
        if _is_insufficient_quota(exc):
            return ModelError(msg, code="insufficient_quota")
        return RateLimitError(
            msg, code="rate_limit", retry_after=_extract_retry_seconds(exc)
        )
    if isinstance(exc, AnyLLMError):
        if any(
            k in msg.lower()
            for k in ("prompt is too long", "context length", "maximum context")
        ):
            return PromptTooLongError(msg, code="context_length_exceeded")
        error_type = str(getattr(exc, "error_type", None) or "").lower()
        if (
            isinstance(exc, (UpstreamProviderError, GatewayTimeoutError))
            or status in _TRANSIENT_STATUS_CODES
            or error_type in _TRANSIENT_ERROR_TYPES
        ):
            code = str(
                getattr(exc, "code", None) or error_type or status or type(exc).__name__
            )
            return TransientModelError(
                msg, code=code, retry_after=_extract_retry_seconds(exc)
            )
    if _is_transient_transport(exc):
        return TransientModelError(msg, code=type(exc).__name__)
    return ModelError(msg, code=str(getattr(exc, "code", None) or type(exc).__name__))


def extract_usage(raw_usage: Any) -> Usage:
    total = getattr(raw_usage, "total_tokens", None)
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None) or getattr(
        raw_usage, "input_tokens_details", None
    )
    completion_details = getattr(
        raw_usage, "completion_tokens_details", None
    ) or getattr(raw_usage, "output_tokens_details", None)
    cache_read = (
        getattr(prompt_details, "cached_tokens", None)
        or getattr(raw_usage, "cache_read_input_tokens", None)
        or 0
    )
    cache_write = (
        getattr(prompt_details, "cache_write_tokens", None)
        or getattr(raw_usage, "cache_creation_input_tokens", None)
        or 0
    )
    return Usage(
        input_tokens=_first_int(raw_usage, "prompt_tokens", "input_tokens"),
        output_tokens=_first_int(raw_usage, "completion_tokens", "output_tokens"),
        cache_read_tokens=int(cache_read),
        cache_write_tokens=int(cache_write),
        reasoning_tokens=int(
            getattr(completion_details, "reasoning_tokens", None) or 0
        ),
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
    copied_control = deepcopy(cache_control)
    for msg in reversed(wire_messages):
        if msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": copied_control}
            ]
            return
        if isinstance(content, list) and content:
            for block in reversed(content):
                if isinstance(block, dict) and block.get("type") not in (
                    "thinking",
                    "redacted_thinking",
                ):
                    block["cache_control"] = copied_control
                    return


def tools_wire(
    request: ModelRequest, encode_tool: Callable[[ToolSpec], dict[str, Any]]
) -> list[dict[str, Any]] | None:
    out = [encode_tool(t) for t in request.tools]
    out.extend(deepcopy(bt) for bt in request.builtin_tools)
    return out or None


def extract_sources(items: Any) -> tuple[dict[str, str], ...]:
    if not items or isinstance(items, (str, bytes, dict)):
        return ()
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for item in items:
        target = _field(item, "url_citation") or item
        url_str = str(_field(target, "url") or "").strip()
        if not url_str or url_str in seen:
            continue
        seen.add(url_str)
        sources.append({"title": str(_field(target, "title") or ""), "url": url_str})
    return tuple(sources)


def str_attr(obj: Any, attr: str, default: str = "") -> str:
    return str(getattr(obj, attr, None) or default)


def request_options(request: ModelRequest) -> dict[str, Any]:
    options = dict(request.provider_options)
    if request.extra_body:
        options["extra_body"] = deepcopy(request.extra_body)
    if request.extra_headers:
        options["extra_headers"] = dict(request.extra_headers)
    return options


_TRANSIENT_EXC_NAMES = frozenset(
    {
        "RemoteProtocolError",
        "ConnectError",
        "ReadError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteError",
        "ChunkedEncodingError",
        "IncompleteRead",
    }
)
_TRANSIENT_STATUS_CODES = frozenset({408, 500, 502, 503, 504, 529})
_TRANSIENT_ERROR_TYPES = frozenset({"overloaded_error", "server_error", "api_error"})
_RETRY_HEADERS = (
    ("retry-after", 1.0),
    ("Retry-After", 1.0),
    ("retry-after-ms", 0.001),
    ("Retry-After-Ms", 0.001),
)


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _first_int(obj: Any, *attrs: str) -> int:
    for attr in attrs:
        if (val := getattr(obj, attr, None)) is not None:
            return int(val)
    return 0


def _media_type(block: ImageBlock | DocumentBlock) -> str:
    if block.media_type:
        return block.media_type
    return "image/png" if isinstance(block, ImageBlock) else "application/pdf"


def _parse_retry_after(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(str(raw).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_retry_seconds(exc: Exception) -> float | None:
    if (direct := _parse_retry_after(getattr(exc, "retry_after", None))) is not None:
        return direct
    for target in (exc, getattr(exc, "original_exception", None), exc.__cause__):
        for headers in (
            getattr(target, "headers", None),
            getattr(getattr(target, "response", None), "headers", None),
        ):
            getter = getattr(headers, "get", None)
            if not callable(getter):
                continue
            for key, scale in _RETRY_HEADERS:
                if (parsed := _parse_retry_after(getter(key))) is not None:
                    return parsed * scale
    return None


def _is_insufficient_quota(exc: Exception) -> bool:
    fields = (getattr(exc, "code", None), getattr(exc, "error_type", None))
    if any(str(v or "").lower() == "insufficient_quota" for v in fields):
        return True
    msg = str(exc).lower()
    return "insufficient_quota" in msg or "exceeded your current quota" in msg


def _is_transient_transport(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (ConnectionError, TimeoutError, httpx.TransportError)):
            return True
        if type(cur).__name__ in _TRANSIENT_EXC_NAMES:
            return True
        orig = getattr(cur, "original_exception", None)
        cur = (
            (orig if isinstance(orig, BaseException) else None)
            or cur.__cause__
            or cur.__context__
        )
    return False
